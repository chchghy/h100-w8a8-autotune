#pragma once

#include <cuda_runtime_api.h>

namespace deepseek_gemm::h100_experiment
{
char const* native_sm90_int8_config(int m);
void native_sm90_int8_run(int m, void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, cudaStream_t stream);
bool native_sm90_v16_supports_shape(int m, int n, int k);
char const* native_sm90_unified_config(int m, int n, int k);
void native_sm90_unified_run(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream);
char const* native_sm90_fused_config(int m, int n, int k);
void native_sm90_fused_run(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream);
char const* native_sm90_fused_tune_config(int mode, int m, int n, int k);
void native_sm90_fused_tune_run(int mode, int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream);
bool native_sm90_fused_tune_resources_ok(int mode);
void native_sm90_v16_run_shape(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream);
void native_sm90_v16_run_wide(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream);
}
