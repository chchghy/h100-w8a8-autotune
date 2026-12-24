#pragma once

#include <functional>
#include <vector>

#include <algorithm>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <cuda_runtime.h>

#define CHECK_CUDA_RESULT(ret)                                                                                         \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t _err = (ret);                                                                                      \
        if (_err != cudaSuccess)                                                                                       \
        {                                                                                                              \
            fprintf(stderr, "%-5d: %s %d, CHECK_CUDA_RESULT failed with: %d\n", getpid(), __FILE__, __LINE__, _err);   \
            exit(EXIT_FAILURE);                                                                                        \
        };                                                                                                             \
    } while (0)

class BenchmarkHelper
{
public:
    BenchmarkHelper(){};

    void Initialize()
    {
        CHECK_CUDA_RESULT(cudaMalloc(&_cache, _cache_size));
        CHECK_CUDA_RESULT(cudaStreamCreate(&_stream));
    }

    void Finalize()
    {
        CHECK_CUDA_RESULT(cudaFree(_cache));
        CHECK_CUDA_RESULT(cudaStreamSynchronize(_stream));
        CHECK_CUDA_RESULT(cudaStreamDestroy(_stream));
    }

    // return cost time(us) of the function
    float Benchmark(std::function<void(cudaStream_t)> const& func, int warmup = 100, int iteration = 100)
    {
        if (iteration > 2000)
        {
            iteration = 2000;
        }

        std::vector<cudaEvent_t> strat_events(iteration), stop_events(iteration);
        std::vector<float> cost_ms(iteration);

        for (int i = 0; i < iteration; ++i)
        {
            CHECK_CUDA_RESULT(cudaEventCreate(&strat_events[i]));
            CHECK_CUDA_RESULT(cudaEventCreate(&stop_events[i]));
        }

        for (int i = 0; i < warmup; ++i)
        {
            func(_stream);
        }

        CHECK_CUDA_RESULT(cudaStreamSynchronize(_stream));

        for (int i = 0; i < iteration; ++i)
        {
            ClearCache(_stream);
            CHECK_CUDA_RESULT(cudaEventRecord(strat_events[i], _stream));
            func(_stream);
            CHECK_CUDA_RESULT(cudaEventRecord(stop_events[i], _stream));
        }
        CHECK_CUDA_RESULT(cudaDeviceSynchronize());
        for (int i = 0; i < iteration; ++i)
        {
            CHECK_CUDA_RESULT(cudaEventElapsedTime(&cost_ms[i], strat_events[i], stop_events[i]));
        }

        std::sort(cost_ms.begin(), cost_ms.end());
        double execute_time = 0.0;
        int eff_iteration = iteration * 0.95;
        for (int i = 0; i < eff_iteration; ++i)
        {
            execute_time += cost_ms[i];
        }

        for (int i = 0; i < iteration; ++i)
        {
            CHECK_CUDA_RESULT(cudaEventDestroy(strat_events[i]));
            CHECK_CUDA_RESULT(cudaEventDestroy(stop_events[i]));
        }

        return execute_time / eff_iteration * 1000;
    }

private:
    void ClearCache(cudaStream_t stream)
    {
        CHECK_CUDA_RESULT(cudaMemsetAsync(_cache, 0, _cache_size, stream));
    }

    cudaStream_t _stream = nullptr;
    void* _cache;

    static int32_t const _cache_size = 256 * 1024 * 1024;
};
