#include "native_sm90_int8.cuh"

#include <cuda_runtime_api.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace
{
namespace native = deepseek_gemm::h100_experiment;
thread_local std::string last_error;

void check_shape(int mode, int m, int n, int k)
{
    if (mode < 1000 || m <= 0 || n <= 0 || k <= 0)
        throw std::invalid_argument("latest GEMM requires a generated mode >= 1000 and positive M/N/K");
}

template <class Function>
int checked(Function function)
{
    last_error.clear();
    try
    {
        function();
        return 0;
    }
    catch (std::exception const& error)
    {
        last_error = error.what();
    }
    catch (...)
    {
        last_error = "unknown latest GEMM exception";
    }
    return -1;
}
}

extern "C" char const* mygemm_latest_last_error()
{
    return last_error.c_str();
}

extern "C" int mygemm_full_tune_supports(int mode, int m, int n, int k)
{
    return mode >= 1000 && m > 0 && n > 0 && k > 0
        && native::native_sm90_fused_tune_config(mode, m, n, k) != nullptr;
}

extern "C" int mygemm_full_tune_resources_ok(int mode)
{
    int supported = 0;
    int const status = checked([&] {
        if (mode >= 1000)
            supported = native::native_sm90_fused_tune_resources_ok(mode);
    });
    return status == 0 ? supported : -1;
}

extern "C" int mygemm_full_get_info(int mode, int m, int n, int k,
    char* config, size_t capacity, size_t* workspace_bytes)
{
    return checked([&] {
        check_shape(mode, m, n, k);
        if (!config || !workspace_bytes || capacity == 0)
            throw std::invalid_argument("invalid latest GEMM information buffer");
        auto const* text = native::native_sm90_fused_tune_config(mode, m, n, k);
        if (!text)
            throw std::invalid_argument("latest generated mode does not support this shape");
        auto const size = std::strlen(text) + 1;
        if (size > capacity)
            throw std::invalid_argument("latest GEMM configuration buffer is too small");
        std::memcpy(config, text, size);
        *workspace_bytes = 0;
    });
}

extern "C" int mygemm_full_run(int mode, int m, int n, int k, void* workspace,
    void const* a, void const* a_scale, void const* b, void const* b_scale, void* output, void* stream)
{
    (void) workspace;
    return checked([&] {
        check_shape(mode, m, n, k);
        native::native_sm90_fused_tune_run(mode, m, n, k, a, a_scale, b, b_scale,
            output, reinterpret_cast<cudaStream_t>(stream));
        auto const status = cudaGetLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    });
}
