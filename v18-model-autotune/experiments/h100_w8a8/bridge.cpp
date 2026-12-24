#include "int8_gemm.h"
#include "hopper_cutlass_int8.cuh"
#if defined(MYGEMM_NATIVE_SM90)
#include "native_sm90_int8.cuh"
#endif
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
#include "native_sm90_pingpong.cuh"
#endif

#include <cuda_runtime_api.h>

#include <cstring>
#include <exception>
#include <limits>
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
#if defined(MYGEMM_VLLM_CUTLASS_REPRO)
    constexpr char prefix[] = "vllm_repro_sm90_tile=";
#else
    constexpr char prefix[] = "hopper_cutlass_sm90_tile=";
#endif
    return std::string(prefix) + std::to_string(info.tile_m) + "x"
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

#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
namespace
{
using namespace deepseek_gemm::h100_experiment;

char const* full_shapes_native_config(int m, int n, int k)
{
    if (n == 4096 && k == 4096)
        return native_sm90_int8_config(m);
    constexpr int max_k = std::numeric_limits<int32_t>::max() / (128 * 128);
    auto const m_tiles = (static_cast<uint64_t>(m) + 127) / 128;
    auto const n_tiles = static_cast<uint64_t>(n / 128);
    if (m >= 4096 && native_sm90_pingpong_uses_cluster(m) && n % 128 == 0 && k % 128 == 0
        && k <= max_k && (m_tiles * n_tiles) % 4 == 0)
        return "native_sm90_128x128x128_tma_wgmma_pingpong6_2wg_tma_store2_mc2_async_pipeline_scale_broadcast";
    return nullptr;
}
constexpr char runtime_v16[] = "native_sm90_v16_runtime";
constexpr char runtime_wide[] = "native_sm90_v16_wide";
constexpr char runtime_scale[] = "native_sm90_pingpong_runtime_scale_broadcast";

// The measured exceptions had >5% throughput advantage from the median latency and won at least five of six rounds.
bool hybrid_small_uses_fused(int m, int n, int k)
{
    return m > 16
        || (n == 2560 && k == 5120 && (m == 12 || m == 13 || m == 16))
        || (n == 5120 && k == 2048 && m >= 9 && m <= 16)
        || (n == 5120 && k == 4096 && m == 16)
        || (n == 25600 && k == 5120 && m >= 13 && m <= 16);
}

char const* select_full_config(int mode, int m, int n, int k)
{
    if (mode >= 10)
    {
        if (auto const* config = native_sm90_fused_tune_config(mode, m, n, k))
            return config;
        throw std::invalid_argument("forced fused SM90 tune candidate does not support this mode or shape");
    }
    if (mode == 0)
        return nullptr;
    if (mode == 8 && !hybrid_small_uses_fused(m, n, k))
        return nullptr;
    if (mode == 6)
    {
        if (auto const* config = native_sm90_unified_config(m, n, k))
            return config;
        throw std::invalid_argument("unified SM90 kernel does not support this shape");
    }
    if (mode == 7 || mode == 8)
    {
        if (auto const* config = native_sm90_fused_config(m, n, k))
            return config;
        throw std::invalid_argument("fused SM90 kernel does not support this shape");
    }
    bool const retuned = mode == 5;
    if ((mode == 4 || (retuned && n >= 5120)) && m > 64 && m <= 128
        && native_sm90_v16_supports_shape(m, n, k))
        return runtime_wide;
    bool const keep_fixed_v16 = retuned && m == 1024 && n == 4096 && k == 4096;
    if ((mode == 3 || retuned) && !keep_fixed_v16
        && m >= 1024 && m < 4096 && native_sm90_pingpong_uses_cluster(m)
        && n % 256 == 0 && k % 128 == 0 && k <= std::numeric_limits<int32_t>::max() / (128 * 128))
        return runtime_scale;
    if (auto const* selected = full_shapes_native_config(m, n, k))
        return selected;
    if ((mode == 2 || mode == 3 || (retuned && m >= 32)) && native_sm90_v16_supports_shape(m, n, k))
        return runtime_v16;
    return nullptr;
}

}

extern "C" int mygemm_full_tune_supports(int mode, int m, int n, int k)
{
    if (mode < 10 || m <= 0 || n <= 0 || k <= 0)
        return 0;
    return native_sm90_fused_tune_config(mode, m, n, k) != nullptr ? 1 : 0;
}

extern "C" int mygemm_full_tune_resources_ok(int mode)
{
    clear_error();
    try
    {
        if (mode < 10)
            return 0;
        return native_sm90_fused_tune_resources_ok(mode) ? 1 : 0;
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

extern "C" int mygemm_full_get_info(int optimized, int m, int n, int k,
    char* config, size_t config_capacity, size_t* workspace_bytes)
{
    clear_error();
    try
    {
        if (m <= 0 || n <= 0 || k <= 0 || !config || !workspace_bytes)
            throw std::invalid_argument("invalid full-shape get_info arguments");
        auto const* native = select_full_config(optimized, m, n, k);
        std::string text;
        if (native)
        {
            text = native;
            *workspace_bytes = 0;
        }
        else
        {
            auto const [gemm, selected] = Dispatcher::Instance().get_best_gemm(m, n, k);
            if (!gemm)
                throw std::runtime_error("no best GEMM entry for requested shape");
            text = selected.to_string();
            *workspace_bytes = Dispatcher::Instance().get_gemm_workspace_bytes(m, n, k);
        }
        if (text.size() >= config_capacity)
            throw std::runtime_error("config output buffer is too small");
        std::memcpy(config, text.c_str(), text.size() + 1);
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

extern "C" int mygemm_full_run(int optimized, int m, int n, int k, void* workspace,
    void const* a, void const* a_scale, void const* b, void const* b_scale, void* output, void* stream)
{
    clear_error();
    try
    {
        if (m <= 0 || n <= 0 || k <= 0 || !a || !a_scale || !b || !b_scale || !output)
            throw std::invalid_argument("invalid full-shape GEMM arguments");
        auto const cuda_stream = reinterpret_cast<cudaStream_t>(stream);
        if (auto const* native = select_full_config(optimized, m, n, k))
        {
            if (optimized >= 10)
                native_sm90_fused_tune_run(optimized, m, n, k, a, a_scale, b, b_scale, output, cuda_stream);
            else if (optimized == 7 || optimized == 8)
                native_sm90_fused_run(m, n, k, a, a_scale, b, b_scale, output, cuda_stream);
            else if (optimized == 6)
                native_sm90_unified_run(m, n, k, a, a_scale, b, b_scale, output, cuda_stream);
            else if (native == runtime_wide)
                native_sm90_v16_run_wide(m, n, k, a, a_scale, b, b_scale, output, cuda_stream);
            else if (native == runtime_v16)
                native_sm90_v16_run_shape(m, n, k, a, a_scale, b, b_scale, output, cuda_stream);
            else if (native != runtime_scale && n == 4096 && k == 4096)
                native_sm90_int8_run(m, a, a_scale, b, b_scale, output, cuda_stream);
            else
                native_sm90_pingpong_run_shape(m, n, k, a, a_scale, b, b_scale, output, cuda_stream);
        }
        else
        {
            auto const [gemm, selected] = Dispatcher::Instance().get_best_gemm(m, n, k);
            if (!gemm)
                throw std::runtime_error("no best GEMM entry for requested shape");
            gemm(workspace, a, a_scale, b, b_scale, output, m, n, k, cuda_stream);
        }
        auto const status = cudaGetLastError();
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
#endif
