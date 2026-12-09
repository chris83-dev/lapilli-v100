# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC  (Lapilli) 70: Lapilli is for V100 cards only (Volta, compute capability 7.0). It follows
#                   CMAKE_CUDA_ARCHITECTURES, which defaults to 70; any other capability is refused here (upstream Basalt's
#                   120 and 121 are Blackwell's: build upstream Basalt for those cards).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "CUDA architectures" FORCE)   # (Lapilli) the V100, on x86-64 and Arm64 alike
endif()

set(BASALT_CUDA_CC "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 70-real is still 70
  # (Lapilli) the V100 only
  if(NOT _base STREQUAL "70")
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': Lapilli is for V100 cards only (compute capability 7.0: -DCMAKE_CUDA_ARCHITECTURES=70). For a Blackwell card, build upstream Basalt: https://github.com/jesdga95/basalt")
  endif()
  set(BASALT_CUDA_CC ${_base})
endforeach()
# the architecture of the targets that use the FP4 / block-scaled tensor-core instructions. (Lapilli) sm_70 with every CUDA
# toolkit: their Blackwell instructions sit behind __CUDA_ARCH__ guards, and these targets also hold V100 kernels the engine
# launches (window_gemm_v70.cu, the sm_70 paths of the prompt kernels q8_gemm, fp8_gemm, moe_fp4, fp4_dense). Built for
# sm_120a alone, as CUDA 12.8 and 12.9 did before v0.13, the V100 found no image of them ("no kernel image").
set(BASALT_CUDA_ARCH_A "70")
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
