#include "native_sm90_int8.cuh"
#include "int8_gemm.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

extern "C" int mygemm_smallm_wgmma_transpose_mode_run(int mode, int m, int n, int k,
    void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, void* stream);
extern "C" int mygemm_wgmma_splitk2_run(int m, int n, int k, void* workspace,
    void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, void* stream);

namespace
{
namespace native = deepseek_gemm::h100_experiment;
thread_local std::string last_error;
constexpr int kSmallMTransposeModeBase = 10'000'000;
constexpr int kSmallMTransposeModeCount = 10;
constexpr int kSmallMTransposeN8ModeBase = 20'000'000;
constexpr int kUnifiedMode = 30'000'000;
constexpr int kSplitK2Mode = 40'000'000;
using WarpDispatcher = deepseek_gemm::mygemm::Dispatcher;
struct WarpEntry { int mode; WarpDispatcher::Config config; };
WarpEntry const warp_entries[] = {
#define WARP_CANDIDATE(MODE, MB, NB, MW, NW, GRID, MASK, SPLIT, SLICE, DYNAMIC, SIZE) \
    {MODE, {MB, NB, MW, NW, GRID, MASK, SPLIT, SLICE, DYNAMIC, SIZE}},
#include "latest_generated_warp.inc"
#undef WARP_CANDIDATE
    {-1, {}}
};
WarpEntry const* warp_entry(int mode)
{
    for (auto const& entry : warp_entries)
        if (entry.mode == mode) return &entry;
    return nullptr;
}
bool warp_supports(WarpEntry const& entry, int m, int n, int k)
{
    return m > 0 && n > 0 && k > 0 && entry.config.is_ok(m, n, k)
        && WarpDispatcher::Instance().gemm(entry.config) != nullptr;
}

bool smallm_transpose_mode(int mode)
{
    return (mode >= kSmallMTransposeModeBase
               && mode < kSmallMTransposeModeBase + kSmallMTransposeModeCount)
        || (mode >= kSmallMTransposeN8ModeBase
            && mode < kSmallMTransposeN8ModeBase + kSmallMTransposeModeCount);
}

bool unified_mode(int mode)
{
    return mode == kUnifiedMode;
}

bool splitk2_mode(int mode)
{
    return mode == kSplitK2Mode;
}

bool splitk2_supports(int mode, int m, int n, int k)
{
    return splitk2_mode(mode) && (m == 64 || m == 128) && n == 5120 && k == 12800;
}

int smallm_transpose_variant(int mode)
{
    return mode >= kSmallMTransposeN8ModeBase
        ? 10 + mode - kSmallMTransposeN8ModeBase
        : mode - kSmallMTransposeModeBase;
}

bool smallm_transpose_supports(int mode, int m, int n, int k)
{
    constexpr int kMaxInt8K = std::numeric_limits<int32_t>::max() / (128 * 128);
    if (!smallm_transpose_mode(mode) || m < 1 || m > 128 || n <= 0 || n % 64 != 0
        || k <= 0 || k > kMaxInt8K)
        return false;
    int const variant = smallm_transpose_variant(mode);
    if (variant >= 10 && m > 16)
        return false;
    int const tile_k = variant % 10 < 5 ? 128 : 256;
    return k % tile_k == 0;
}

std::string smallm_transpose_config(int mode)
{
    int const variant = smallm_transpose_variant(mode);
    int const tile_n = variant >= 10 ? 8 : 16;
    int const tile_k = variant % 10 < 5 ? 128 : 256;
    int const stages = 2 + variant % 5;
    return "wgmma_transpose_Ct_BAt_Tile64x" + std::to_string(tile_n) + "x" + std::to_string(tile_k)
        + "_stages" + std::to_string(stages) + "_wait_fence";
}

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
    if (auto const* entry = warp_entry(mode))
        return warp_supports(*entry, m, n, k);
    if (smallm_transpose_mode(mode))
        return smallm_transpose_supports(mode, m, n, k);
    if (unified_mode(mode))
        return native::native_sm90_unified_config(m, n, k) != nullptr;
    if (splitk2_mode(mode))
        return splitk2_supports(mode, m, n, k);
    return mode >= 1000 && m > 0 && n > 0 && k > 0
        && native::native_sm90_fused_tune_config(mode, m, n, k) != nullptr;
}

extern "C" int mygemm_full_tune_resources_ok(int mode)
{
    int supported = 0;
    int const status = checked([&] {
        if (auto const* entry = warp_entry(mode))
            supported = WarpDispatcher::Instance().gemm(entry->config) != nullptr;
        else if (smallm_transpose_mode(mode))
            supported = 1;
        else if (unified_mode(mode))
            supported = 1;
        else if (splitk2_mode(mode))
            supported = 1;
        else if (mode >= 1000)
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
        auto const* entry = warp_entry(mode);
        std::string warp_text;
        std::string transpose_text;
        std::string unified_text;
        std::string splitk_text;
        if (entry)
        {
            if (!warp_supports(*entry, m, n, k))
                throw std::invalid_argument("warp MMA mode does not support this shape");
            warp_text = "warp_mma_" + entry->config.to_string();
        }
        else if (smallm_transpose_mode(mode))
        {
            if (!smallm_transpose_supports(mode, m, n, k))
                throw std::invalid_argument("small-M WGMMA transpose candidate does not support this shape");
            transpose_text = smallm_transpose_config(mode);
        }
        else if (unified_mode(mode))
        {
            auto const* unified = native::native_sm90_unified_config(m, n, k);
            if (!unified)
                throw std::invalid_argument("unified SM90 GEMM does not support this shape");
            unified_text = unified;
        }
        else if (splitk2_mode(mode))
        {
            if (!splitk2_supports(mode, m, n, k))
                throw std::invalid_argument("WGMMA Split-K=2 supports only M=64/128, N=5120, K=12800");
            splitk_text = m == 64 ? "wgmma_splitk2_Tile64x64x256" : "wgmma_splitk2_Tile64x128x256";
        }
        char const* text = nullptr;
        if (entry)
            text = warp_text.c_str();
        else if (smallm_transpose_mode(mode))
            text = transpose_text.c_str();
        else if (unified_mode(mode))
            text = unified_text.c_str();
        else if (splitk2_mode(mode))
            text = splitk_text.c_str();
        else
            text = native::native_sm90_fused_tune_config(mode, m, n, k);
        if (!text)
            throw std::invalid_argument("latest generated mode does not support this shape");
        auto const size = std::strlen(text) + 1;
        if (size > capacity)
            throw std::invalid_argument("latest GEMM configuration buffer is too small");
        std::memcpy(config, text, size);
        *workspace_bytes = entry ? entry->config.total_workspace_bytes(m, n, k)
            : (splitk2_mode(mode) ? static_cast<size_t>(2) * m * n * sizeof(int32_t) : 0);
    });
}

extern "C" int mygemm_full_run(int mode, int m, int n, int k, void* workspace,
    void const* a, void const* a_scale, void const* b, void const* b_scale, void* output, void* stream)
{
    (void) workspace;
    return checked([&] {
        check_shape(mode, m, n, k);
        if (splitk2_mode(mode))
        {
            if (!splitk2_supports(mode, m, n, k))
                throw std::invalid_argument("WGMMA Split-K=2 does not support this shape");
            auto const status = mygemm_wgmma_splitk2_run(m, n, k, workspace, a, a_scale, b, b_scale,
                output, stream);
            if (status != static_cast<int>(cudaSuccess))
                throw std::runtime_error(cudaGetErrorString(static_cast<cudaError_t>(status)));
        }
        else if (auto const* entry = warp_entry(mode))
        {
            if (!warp_supports(*entry, m, n, k))
                throw std::invalid_argument("warp MMA mode does not support this shape");
            auto const launch = WarpDispatcher::Instance().gemm(entry->config);
            launch(workspace, a, a_scale, b, b_scale, output, m, n, k,
                reinterpret_cast<cudaStream_t>(stream));
        }
        else if (smallm_transpose_mode(mode))
        {
            if (!smallm_transpose_supports(mode, m, n, k))
                throw std::invalid_argument("small-M WGMMA transpose candidate does not support this shape");
            auto const status = mygemm_smallm_wgmma_transpose_mode_run(smallm_transpose_variant(mode),
                m, n, k, a, a_scale, b, b_scale, output, stream);
            if (status != static_cast<int>(cudaSuccess))
                throw std::runtime_error(cudaGetErrorString(static_cast<cudaError_t>(status)));
        }
        else if (unified_mode(mode))
        {
            if (!native::native_sm90_unified_config(m, n, k))
                throw std::invalid_argument("unified SM90 GEMM does not support this shape");
            native::native_sm90_unified_run(m, n, k, a, a_scale, b, b_scale,
                output, reinterpret_cast<cudaStream_t>(stream));
        }
        else
            native::native_sm90_fused_tune_run(mode, m, n, k, a, a_scale, b, b_scale,
                output, reinterpret_cast<cudaStream_t>(stream));
        auto const status = cudaGetLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    });
}
