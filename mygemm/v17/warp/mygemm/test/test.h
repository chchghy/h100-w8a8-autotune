#pragma once

#include <cuda_runtime.h>

cudaError_t bf162fp32_convert(void* d_in, void* d_out, int num_elements, cudaStream_t stream);
