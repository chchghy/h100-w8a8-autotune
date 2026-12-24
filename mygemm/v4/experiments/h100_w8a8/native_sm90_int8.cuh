#pragma once

#include <cuda_runtime_api.h>

namespace deepseek_gemm::h100_experiment
{
char const* native_sm90_int8_config(int m);
void native_sm90_int8_run(int m, void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, cudaStream_t stream);
}
