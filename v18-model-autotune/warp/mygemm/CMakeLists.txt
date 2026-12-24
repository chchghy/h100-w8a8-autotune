set(MYGEMM_CODE_GEN_DIR "" CACHE PATH "Use a specific generated Dispatcher and kernel set")

if(MYGEMM_CODE_GEN_DIR)
  set(code_gen_dir "${MYGEMM_CODE_GEN_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/code_gen/init_dispatcher.cpp")
  set(code_gen_dir "${CMAKE_CURRENT_SOURCE_DIR}/code_gen")
else()
  # A fresh checkout can build the fallback set before any H100 timing data exists.
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(toolkit "${CMAKE_CURRENT_SOURCE_DIR}/scripts/toolkit.py")
  set(code_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/code_gen")
  set(template_file "${CMAKE_CURRENT_BINARY_DIR}/func.data")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${toolkit}")
  execute_process(COMMAND "${Python3_EXECUTABLE}" "${toolkit}" gen-func
    OUTPUT_FILE "${template_file}" COMMAND_ERROR_IS_FATAL ANY)
  execute_process(COMMAND "${Python3_EXECUTABLE}" "${toolkit}" split --lines-per-file=4
    --template-file "${template_file}" --code-gen-dir "${code_gen_dir}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" COMMAND_ERROR_IS_FATAL ANY)
endif()

if(NOT EXISTS "${code_gen_dir}/init_dispatcher.cpp")
  message(FATAL_ERROR "Missing generated dispatcher in ${code_gen_dir}")
endif()
file(GLOB generated_sources CONFIGURE_DEPENDS "${code_gen_dir}/*.cu" "${code_gen_dir}/*.cpp")

add_library(my_gemm STATIC int8_gemm.cu ${generated_sources})
target_include_directories(my_gemm PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(my_gemm PUBLIC CUDA::cudart)
target_compile_features(my_gemm PUBLIC cxx_std_17)
set_target_properties(my_gemm PROPERTIES CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_compile_options(my_gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_90a>)

if(DEEPSEEK_GEMM_BUILD_TESTS)
  add_executable(test_my_gemm test/test.cu test/test_per_channel_gemm.cpp)
  target_link_libraries(test_my_gemm PRIVATE my_gemm)
  set_target_properties(test_my_gemm PROPERTIES CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(test_my_gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_90a>)
endif()
