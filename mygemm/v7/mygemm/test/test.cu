#include <cuda_bf16.h>
#include <algorithm>
#include <functional>
#include <type_traits>
#include <cuda_runtime.h>

__global__ void bf162fp32(__nv_bfloat16* in, float* out, int Num)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (; tid < Num; tid += stride)
    {
        out[tid] = __bfloat162float(in[tid]);
    }
}

cudaError_t bf162fp32_convert(void* d_in, void* d_out, int num_elements, cudaStream_t stream)
{
    int const threads_per_block = 256;
    int blocks = std::min(1024, (num_elements + threads_per_block - 1) / threads_per_block);
    blocks = std::max(1, blocks);

    bf162fp32<<<blocks, threads_per_block, 0, stream>>>((__nv_bfloat16*) d_in, (float*) d_out, num_elements);
    return cudaGetLastError();
}
