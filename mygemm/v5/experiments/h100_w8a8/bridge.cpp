#include "int8_gemm.h"
#include "hopper_cutlass_int8.cuh"
#if defined(MYGEMM_NATIVE_SM90)
#include "native_sm90_int8.cuh"
#endif

#include <cuda_runtime_api.h>

#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

namespace
{
using deepseek_gemm::mygemm::Dispatcher;
thread_local std::string last_error;

void clear_error()
{
    last_error.clear();
}

void set_error(char const* message)
{
    last_error = message ? message : "unknown C++ exception";
}

#if defined(MYGEMM_HOPPER_AUTO) || defined(MYGEMM_HOPPER_M_TILE)
std::string hopper_config_text(int m)
{
    auto const info = deepseek_gemm::h100_experiment::hopper_cutlass_config_info(m);
#if defined(MYGEMM_HOPPER_AUTO)
    return std::string("hopper_cutlass_sm90_tile=") + std::to_string(info.tile_m) + "x"
        + std::to_string(info.tile_n) + "x" + std::to_string(info.tile_k) + "_cluster="
        + std::to_string(info.cluster_m) + "x" + std::to_string(info.cluster_n) + "x1_"
        + (info.pingpong ? "tma_pingpong" : "tma");
#else
    return std::string("hopper_cutlass_sm90_tile_m=") + std::to_string(info.tile_m)
        + "_cluster=" + std::to_string(info.cluster_m) + "x" + std::to_string(info.cluster_n)
        + "x1_tma_pingpong";
#endif
}
#endif

}

extern "C" int mygemm_fixed_best_get_info(int m, char* config, size_t config_capacity, size_t* workspace_bytes)
{
    clear_error();
    try
    {
        if (m <= 0 || !config || config_capacity == 0 || !workspace_bytes)
            throw std::invalid_argument("invalid get_info arguments");
#if defined(MYGEMM_NATIVE_SM90)
        if (auto config_text = deepseek_gemm::h100_experiment::native_sm90_int8_config(m))
        {
            auto const length = std::strlen(config_text) + 1;
            if (length > config_capacity)
                throw std::runtime_error("config output buffer is too small");
            std::memcpy(config, config_text, length);
            *workspace_bytes = 0;
            return 0;
        }
#elif defined(MYGEMM_HOPPER_AUTO)
        {
        auto text = hopper_config_text(m);
        if (text.size() + 1 > config_capacity)
            throw std::runtime_error("config output buffer is too small");
        std::memcpy(config, text.c_str(), text.size() + 1);
        *workspace_bytes = deepseek_gemm::h100_experiment::hopper_cutlass_workspace_bytes(m);
        return 0;
        }
#elif defined(MYGEMM_HOPPER_M_TILE)
        if (m >= 128)
        {
            auto text = hopper_config_text(m);
            if (text.size() + 1 > config_capacity)
                throw std::runtime_error("config output buffer is too small");
            std::memcpy(config, text.c_str(), text.size() + 1);
            *workspace_bytes = deepseek_gemm::h100_experiment::hopper_cutlass_workspace_bytes(m);
            return 0;
        }
#endif
        auto [gemm, selected] = Dispatcher::Instance().get_best_gemm(static_cast<uint32_t>(m), 4096, 4096);
        if (!gemm)
            throw std::runtime_error("no best GEMM entry for requested M");
        auto text = selected.to_string();
        if (text.size() + 1 > config_capacity)
            throw std::runtime_error("config output buffer is too small");
        std::memcpy(config, text.c_str(), text.size() + 1);
        *workspace_bytes = Dispatcher::Instance().get_gemm_workspace_bytes(static_cast<uint32_t>(m), 4096, 4096);
        return 0;
    }
    catch (std::exception const& error)
    {
        set_error(error.what());
    }
    catch (...)
    {
        set_error(nullptr);
    }
    return -1;
}

extern "C" int mygemm_fixed_best_run(int m, void* workspace, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, void* stream)
{
    clear_error();
    try
    {
        if (m <= 0 || !a || !a_scale || !b || !b_scale || !output)
            throw std::invalid_argument("invalid GEMM arguments");
#if defined(MYGEMM_NATIVE_SM90)
        if (deepseek_gemm::h100_experiment::native_sm90_int8_config(m))
        {
            deepseek_gemm::h100_experiment::native_sm90_int8_run(
                m, a, a_scale, b, b_scale, output, reinterpret_cast<cudaStream_t>(stream));
            return 0;
        }
#elif defined(MYGEMM_HOPPER_AUTO)
        {
        deepseek_gemm::h100_experiment::hopper_cutlass_run(m, workspace, a, a_scale, b, b_scale, output,
            reinterpret_cast<cudaStream_t>(stream));
        auto status = cudaGetLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        return 0;
        }
#elif defined(MYGEMM_HOPPER_M_TILE)
        if (m >= 128)
        {
            deepseek_gemm::h100_experiment::hopper_cutlass_run(m, workspace, a, a_scale, b, b_scale, output,
                reinterpret_cast<cudaStream_t>(stream));
            auto status = cudaGetLastError();
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
            return 0;
        }
#endif
        auto [gemm, config] = Dispatcher::Instance().get_best_gemm(static_cast<uint32_t>(m), 4096, 4096);
        (void) config;
        if (!gemm)
            throw std::runtime_error("no best GEMM entry for requested M");
        gemm(workspace, a, a_scale, b, b_scale, output, m, 4096, 4096, reinterpret_cast<cudaStream_t>(stream));
        auto status = cudaGetLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        return 0;
    }
    catch (std::exception const& error)
    {
        set_error(error.what());
    }
    catch (...)
    {
        set_error(nullptr);
    }
    return -1;
}

extern "C" char const* mygemm_fixed_best_last_error()
{
    return last_error.c_str();
}
