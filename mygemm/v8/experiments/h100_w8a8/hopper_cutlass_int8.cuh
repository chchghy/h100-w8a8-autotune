#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace deepseek_gemm::h100_experiment
{
struct HopperConfigInfo
{
    int tile_m;
    int tile_n;
    int tile_k;
    int cluster_m;
    int cluster_n;
    bool pingpong;
};

HopperConfigInfo hopper_cutlass_config_info(int m);
size_t hopper_cutlass_workspace_bytes(int m);
void hopper_cutlass_run(int m, void* workspace, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream);
}
