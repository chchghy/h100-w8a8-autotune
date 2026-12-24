#pragma once

#include <cuda_runtime_api.h>

namespace deepseek_gemm::h100_experiment
{
constexpr bool native_sm90_pingpong_uses_cluster(int m)
{
    return m > 0 && (((static_cast<unsigned int>(m) + 127) / 128) % 2 == 0);
}

void native_sm90_pingpong_run(int m, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream);

void native_sm90_pingpong_run_shape(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream);
}
