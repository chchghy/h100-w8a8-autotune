cmake_minimum_required(VERSION 3.24)
project(mygemm_fixed_best LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT DEFINED MYGEMM_DIR OR NOT DEFINED MYGEMM_CODE_GEN_DIR)
  message(FATAL_ERROR "Set MYGEMM_DIR and MYGEMM_CODE_GEN_DIR")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
find_package(CUDAToolkit REQUIRED)

set(MYGEMM_CODE_GEN_DIR "${MYGEMM_CODE_GEN_DIR}" CACHE PATH "Fixed-shape generated kernels")
set(MYGEMM_CUTLASS_ROOT "" CACHE PATH "Optional CUTLASS 4.4.2 source root for the Hopper experiment")
set(MYGEMM_HOPPER_M_TILE "" CACHE STRING "Optional Hopper CUTLASS mode: 64, 128, or auto")
add_subdirectory("${MYGEMM_DIR}" "${CMAKE_BINARY_DIR}/mygemm")

add_library(mygemm_fixed_best SHARED bridge.cpp)
target_link_libraries(mygemm_fixed_best PRIVATE my_gemm CUDA::cudart)
target_compile_features(mygemm_fixed_best PRIVATE cxx_std_17)
set_target_properties(mygemm_fixed_best PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

if(MYGEMM_HOPPER_M_TILE)
  if(NOT MYGEMM_HOPPER_M_TILE STREQUAL "64" AND NOT MYGEMM_HOPPER_M_TILE STREQUAL "128" AND NOT MYGEMM_HOPPER_M_TILE STREQUAL "auto")
    message(FATAL_ERROR "MYGEMM_HOPPER_M_TILE must be 64, 128, or auto")
  endif()
  if(NOT EXISTS "${MYGEMM_CUTLASS_ROOT}/include/cutlass/cutlass.h")
    message(FATAL_ERROR "Set MYGEMM_CUTLASS_ROOT to a CUTLASS source root containing include/cutlass/cutlass.h")
  endif()
  target_sources(mygemm_fixed_best PRIVATE hopper_cutlass_int8.cu)
  if(NOT EXISTS "${MYGEMM_CUTLASS_ROOT}/tools/util/include/cutlass/util/packed_stride.hpp")
    message(FATAL_ERROR "CUTLASS tools/util/include is missing from MYGEMM_CUTLASS_ROOT")
  endif()
  target_include_directories(mygemm_fixed_best PRIVATE
    "${MYGEMM_CUTLASS_ROOT}/include"
    "${MYGEMM_CUTLASS_ROOT}/tools/util/include")
  if(MYGEMM_HOPPER_M_TILE STREQUAL "auto")
    target_compile_definitions(mygemm_fixed_best PRIVATE MYGEMM_HOPPER_AUTO=1)
  else()
    target_compile_definitions(mygemm_fixed_best PRIVATE MYGEMM_HOPPER_M_TILE=${MYGEMM_HOPPER_M_TILE})
  endif()
  # This target's only CUDA translation unit is the optional SM90a Hopper kernel.
  set_target_properties(mygemm_fixed_best PROPERTIES CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(mygemm_fixed_best PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_90a>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
endif()

option(MYGEMM_LINEINFO "Compile kernels with CUDA line information for Nsight Compute" OFF)
if(MYGEMM_LINEINFO)
  target_compile_options(my_gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()
