cmake_minimum_required(VERSION 3.24)
project(deepseek_gemm_w8a8_h100 LANGUAGES CXX CUDA)

if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0)
  message(FATAL_ERROR "H100 mygemm requires NVIDIA CUDA Toolkit 12.0 or newer")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(DEEPSEEK_GEMM_BUILD_TESTS "Build deepseek_gemm tests" OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
find_package(CUDAToolkit REQUIRED)
add_subdirectory(mygemm)
