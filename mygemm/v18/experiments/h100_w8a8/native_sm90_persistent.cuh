#pragma once

#include <cuda_runtime_api.h>

namespace deepseek_gemm::h100_experiment
{
void native_sm90_persistent_run(int m, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream);
}
