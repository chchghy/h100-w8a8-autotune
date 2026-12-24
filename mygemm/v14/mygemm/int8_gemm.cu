#include "int8_gemm.h"
#include "int8_gemm.cuh"
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace deepseek_gemm
{
namespace mygemm
{

thread_local Dispatcher::BEST_GEMM_MAP Dispatcher::fallback_gemm_map;

void padding_zero(int8_t* dst, int8_t const* src, uint32_t M, uint32_t dst_N, uint32_t src_N, cudaStream_t stream)
{
    if (!dst || !src || !M || !src_N || dst_N <= src_N || dst_N % 4 || src_N % 4
        || ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3))
        throw std::invalid_argument("invalid padding_zero arguments");
    auto m_per_group = Dispatcher::get_padding_zero_row_per_group(src_N);
    auto groups = (M + m_per_group - 1) / m_per_group;

    constexpr uint32_t MAX_BLOCK_COUNT = 384;
    uint32_t groups_per_block = (groups + MAX_BLOCK_COUNT - 1) / MAX_BLOCK_COUNT;
    uint32_t block_count = (groups + groups_per_block - 1) / groups_per_block;

    const size_t sm_bytes = Dispatcher::get_padding_zero_sm_bytes(src_N);
    if (sm_bytes > 128 * 1024)
        throw std::invalid_argument("padding_zero exceeds the 0827 shared memory limit");
    auto enable_shared = [&](auto threads)
    {
        if (sm_bytes > 48 * 1024)
        {
            auto status = cudaFuncSetAttribute(padding_zero<decltype(threads)::value>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, sm_bytes);
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
        }
    };

    if (dst_N < 32 * 4)
    {
        constexpr uint32_t THREADS_PER_BLOCK = 32;
        enable_shared(std::integral_constant<uint32_t, THREADS_PER_BLOCK>{});
        padding_zero<THREADS_PER_BLOCK><<<block_count, THREADS_PER_BLOCK, sm_bytes, stream>>>(
            dst, src, M, dst_N, src_N, groups_per_block, m_per_group);
        return;
    }

    if (dst_N < 64 * 4)
    {
        constexpr uint32_t THREADS_PER_BLOCK = 64;
        enable_shared(std::integral_constant<uint32_t, THREADS_PER_BLOCK>{});
        padding_zero<THREADS_PER_BLOCK><<<block_count, THREADS_PER_BLOCK, sm_bytes, stream>>>(
            dst, src, M, dst_N, src_N, groups_per_block, m_per_group);
        return;
    }
    if (dst_N < 128 * 4)
    {
        constexpr uint32_t THREADS_PER_BLOCK = 128;
        enable_shared(std::integral_constant<uint32_t, THREADS_PER_BLOCK>{});
        padding_zero<THREADS_PER_BLOCK><<<block_count, THREADS_PER_BLOCK, sm_bytes, stream>>>(
            dst, src, M, dst_N, src_N, groups_per_block, m_per_group);
        return;
    }
    if (dst_N < 256 * 4)
    {
        constexpr uint32_t THREADS_PER_BLOCK = 256;
        enable_shared(std::integral_constant<uint32_t, THREADS_PER_BLOCK>{});
        padding_zero<THREADS_PER_BLOCK><<<block_count, THREADS_PER_BLOCK, sm_bytes, stream>>>(
            dst, src, M, dst_N, src_N, groups_per_block, m_per_group);
        return;
    }

    {
        constexpr uint32_t THREADS_PER_BLOCK = 512;
        enable_shared(std::integral_constant<uint32_t, THREADS_PER_BLOCK>{});
        padding_zero<THREADS_PER_BLOCK><<<block_count, THREADS_PER_BLOCK, sm_bytes, stream>>>(
            dst, src, M, dst_N, src_N, groups_per_block, m_per_group);
        return;
    }
}

Dispatcher::REDUCE Dispatcher::get_best_reduce(uint32_t m, uint32_t n, uint32_t k_split)
{
    auto iter = best_reduce_map.find(BestReduceKey{m, n, k_split});
    if (iter != best_reduce_map.end())
    {
        return iter->second;
    }
    constexpr uint32_t THREADS_PER_BLOCK = 128;
    uint32_t best_thread_tile_size = 2;
    float best_occupancy = 0;
    for (uint32_t thread_tile_size = 2; thread_tile_size <= 32; thread_tile_size += 2)
    {
        uint32_t block_tile_size = thread_tile_size * THREADS_PER_BLOCK;
        const size_t block_count = (size_t(m) * n + block_tile_size - 1) / block_tile_size;
        const size_t subcore = (block_count + 7) / 8;
        float occ = subcore % 96 / 96.0;
        if (occ > best_occupancy)
        {
            best_occupancy = occ;
            best_thread_tile_size = thread_tile_size;
        }
    }
    switch (best_thread_tile_size)
    {
    case 2: return &reduce_sum<THREADS_PER_BLOCK * 2, 2>;
    case 4: return &reduce_sum<THREADS_PER_BLOCK * 4, 4>;
    case 6: return &reduce_sum<THREADS_PER_BLOCK * 6, 6>;
    case 8: return &reduce_sum<THREADS_PER_BLOCK * 8, 8>;
    case 10: return &reduce_sum<THREADS_PER_BLOCK * 10, 10>;
    case 12: return &reduce_sum<THREADS_PER_BLOCK * 12, 12>;
    case 14: return &reduce_sum<THREADS_PER_BLOCK * 14, 14>;
    case 16: return &reduce_sum<THREADS_PER_BLOCK * 16, 16>;
    case 18: return &reduce_sum<THREADS_PER_BLOCK * 18, 18>;
    case 20: return &reduce_sum<THREADS_PER_BLOCK * 20, 20>;
    case 22: return &reduce_sum<THREADS_PER_BLOCK * 22, 22>;
    case 24: return &reduce_sum<THREADS_PER_BLOCK * 24, 24>;
    case 26: return &reduce_sum<THREADS_PER_BLOCK * 26, 26>;
    case 28: return &reduce_sum<THREADS_PER_BLOCK * 28, 28>;
    case 30: return &reduce_sum<THREADS_PER_BLOCK * 30, 30>;
    case 32: return &reduce_sum<THREADS_PER_BLOCK * 32, 32>;
    };
    return nullptr;
}

cudaError_t Dispatcher::dispatch_gemm(void* d_workspace, void* d_A, void* d_AS, void* d_B, void* d_BS, void* d_C,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) const
{
    constexpr auto max_dim = static_cast<uint32_t>(std::numeric_limits<int>::max());
    if (M > max_dim || N > max_dim || K > max_dim)
        return cudaErrorInvalidValue;
    return dispatch_gemm(d_workspace, d_A, d_B, d_C, d_AS, d_BS,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), stream);
}

cudaError_t Dispatcher::dispatch_gemm(void* workspace, void* A_ptr, void* B_ptr, void* C_ptr, void* SFA_ptr,
    void* SFB_ptr, int m, int n, int k, cudaStream_t stream) const
{
    GEMM gemm = get_best_gemm(m, n, k).first;
    if (!gemm)
    {
        fprintf(stderr, "%s:%d, %s, M = %u, N = %u, K = %u, unsupported shape\n", __FILE__, __LINE__, __func__, m, n,
            k);
        return cudaErrorInvalidValue;
    }
    gemm(workspace, A_ptr, SFA_ptr, B_ptr, SFB_ptr, C_ptr, m, n, k, stream);
    return cudaGetLastError();
}

cudaError_t Dispatcher::dispatch_fallback_gemm(void* d_workspace, void* d_A, void* d_AS, void* d_B, void* d_BS,
    void* d_C, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) const
{
    constexpr auto max_dim = static_cast<uint32_t>(std::numeric_limits<int>::max());
    if (M > max_dim || N > max_dim || K > max_dim)
        return cudaErrorInvalidValue;
    return dispatch_fallback_gemm(d_workspace, d_A, d_B, d_C, d_AS, d_BS,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), stream);
}

cudaError_t Dispatcher::dispatch_fallback_gemm(void* workspace, void* A_ptr, void* B_ptr, void* C_ptr,
    void* SFA_ptr, void* SFB_ptr, int m, int n, int k, cudaStream_t stream) const
{
    auto [gemm, config] = get_fallback_gemm(m, n, k);
    if (!gemm)
    {
        fprintf(stderr, "%s:%d, %s, M = %u, N = %u, K = %u, unsupported shape\n", __FILE__, __LINE__, __func__, m, n,
            k);
        return cudaErrorInvalidValue;
    }
    gemm(workspace, A_ptr, SFA_ptr, B_ptr, SFB_ptr, C_ptr, m, n, k, stream);
    return cudaGetLastError();
}

size_t Dispatcher::get_gemm_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const
{
    auto [gemm, config] = get_best_gemm(m, n, k);
    if (gemm)
    {
        return std::max(size_t(128), config.total_workspace_bytes(m, n, k));
    }
    return 128;
}

size_t Dispatcher::get_fallback_gemm_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const
{
    auto [gemm, config] = get_fallback_gemm(m, n, k);
    if (gemm)
    {
        return std::max(size_t(128), config.total_workspace_bytes(m, n, k));
    }
    return 128;
}

bool Dispatcher::is_support_gemm(uint32_t m, uint32_t n, uint32_t k) const
{
    return get_best_gemm(m, n, k).first != nullptr;
}

std::pair<Dispatcher::GEMM, Dispatcher::Config> Dispatcher::get_best_gemm(
    uint32_t m, uint32_t n, uint32_t k) const
{
    BestGemmConfig config{n, k};

    auto find = [&](const BEST_GEMM_MAP& best_gemm_map) -> std::pair<Dispatcher::GEMM, Dispatcher::Config>
    {
        auto conf_iter = best_gemm_map.find(config);
        if (conf_iter != best_gemm_map.end())
        {
            auto const& gemm_map = conf_iter->second;
            if (gemm_map.size())
            {
                auto gemm_iter = gemm_map.upper_bound(m);
                if (gemm_iter != gemm_map.begin())
                {
                    --gemm_iter;
                }
                return gemm_iter->second;
            }
        }
        return {nullptr, Dispatcher::Config()};
    };

    if (auto res = find(best_gemm_map); res.first != nullptr)
    {
        return res;
    }

    if (auto res = find(fallback_gemm_map); res.first != nullptr)
    {
        return res;
    }

    static std::vector<uint32_t> t_list = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 28, 32, 36,
        40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120, 124, 128, 256, 384,
        512, 640, 768, 896, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192};

    for (auto t : t_list)
    {
        auto fallback_gemm = get_fallback_gemm(t, n, k);
        fallback_gemm_map[config][t] = fallback_gemm;
    }

    {
        int cur_device = 0;
        cudaGetDevice(&cur_device);
        if (cur_device == 0)
        {
            fprintf(stderr, "%s:%d, fallback gemm, N = %u, K = %u\n",
                __FILE__, __LINE__, n, k);
        }
    }

    return find(fallback_gemm_map);
}

std::string Dispatcher::get_best_config_log(uint32_t m, uint32_t n, uint32_t k) const
{
    auto [gemm, config] = get_best_gemm(m, n, k);
    return gemm ? config.to_string(true) : "";
}

std::pair<Dispatcher::GEMM, Dispatcher::Config> Dispatcher::get_fallback_gemm(
    uint32_t m, uint32_t n, uint32_t k) const
{
    uint32_t pref_m_per_block, pref_n_per_block, pref_m_per_warp, pref_n_per_warp;
    uint32_t pref_grid_layout, pref_n_block_swizzel_mask;
    uint32_t pref_k_slice_size, pref_k_slice_count, pref_k_split_count;
    bool pref_enable_k_dynamic_offset;

    if (m >= 4096)
    {
        pref_m_per_block = 96;
        pref_n_per_block = 128;
        pref_m_per_warp = 24;
        pref_n_per_warp = 64;
        pref_grid_layout = (n >= 8192) ? 0 : 1;
        pref_n_block_swizzel_mask = (k > 512 && n < 8192) ? 1 : 0;
    }
    else if (m >= 2048)
    {
        pref_m_per_block = 96;
        pref_n_per_block = (n >= 2048) ? 128 : 64;
        pref_m_per_warp = 24;
        pref_n_per_warp = (n >= 2048) ? 64 : 32;
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 768)
    {
        pref_m_per_block = 96;
        pref_n_per_block = (n >= 2048) ? 128 : 64;
        pref_m_per_warp = 24;
        pref_n_per_warp = (n >= 2048) ? 64 : 32;
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 256)
    {
        pref_m_per_block = 96;
        pref_n_per_block = (n >= 4096) ? 128 : 64;
        pref_m_per_warp = 24;
        pref_n_per_warp = (n >= 2048) ? 64 : 32;
        pref_grid_layout = (n >= 8192) ? 0 : 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 128)
    {
        pref_m_per_block = 64;
        pref_n_per_block = (n >= 4096) ? 128 : 64;
        pref_m_per_warp = (n >= 4096) ? 16 : 24;
        pref_n_per_warp = (n >= 2048) ? 64 : 32;
        pref_grid_layout = (n >= 8192) ? 0 : 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 96)
    {
        pref_m_per_block = 48;
        pref_n_per_block = (n >= 8192) ? 128 : 64;
        pref_m_per_warp = 24;
        pref_n_per_warp = (n >= 2048) ? 32 : 16;
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 64)
    {
        pref_m_per_block = 48;
        pref_n_per_block = (n >= 8192) ? 128 : 64;
        pref_m_per_warp = 24;
        pref_n_per_warp = (n >= 2048) ? 32 : 16;
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 48)
    {
        pref_m_per_block = 48;
        pref_n_per_block = (n >= 4096) ? 64 : 32;
        pref_m_per_warp = 24;
        pref_n_per_warp = (n >= 2048) ? 32 : 16;
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 32)
    {
        pref_m_per_block = 32;
        pref_n_per_block = (n >= 4096) ? 64 : 32;
        pref_m_per_warp = 16;
        pref_n_per_warp = (n >= 2048) ? 32 : 16;
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 24)
    {
        pref_m_per_block = 24;
        pref_n_per_block = (n >= 4096) ? 64 : 32;
        pref_m_per_warp = 24;
        pref_n_per_warp = (n >= 2048) ? 32 : 16;
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 16)
    {
        pref_m_per_block = 32;
        pref_n_per_block = (n >= 4096) ? 64 : 32;
        pref_m_per_warp = 16;
        pref_n_per_warp = (n >= 2048) ? 32 : 16;
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = (k > 512) ? 1 : 0;
    }
    else if (m >= 8)
    {
        pref_m_per_block = 16;
        pref_n_per_block = (n >= 4096) ? 64 : (n >= 2048 ? 32 : (n >= 1024 ? 16 : 8));
        pref_m_per_warp = 8;
        pref_n_per_warp = (n >= 4096) ? 16 : (n >= 2048 ? 16 : (n >= 1024 ? 16 : 8));
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = 0;
    }
    else
    {
        pref_m_per_block = 16;
        pref_n_per_block = (n >= 4096) ? 64 : (n >= 2048 ? 32 : (n >= 1024 ? 16 : 8));
        pref_m_per_warp = (m >= 9) ? 16 : 8;
        pref_n_per_warp = (n >= 4096) ? 16 : (n >= 2048 ? 16 : (n >= 1024 ? 16 : 8));
        pref_grid_layout = 1;
        pref_n_block_swizzel_mask = 0;
    }

    if (n % pref_n_per_block != 0)
    {
        if (n % 64 == 0)
            pref_n_per_block = 64;
        else if (n % 32 == 0)
            pref_n_per_block = 32;
        else if (n % 16 == 0)
            pref_n_per_block = 16;
        else if (n % 8 == 0)
            pref_n_per_block = 8;
        else
            pref_n_per_block = 16;
        if (pref_n_per_block >= 64)
            pref_n_per_warp = std::min(pref_n_per_warp, (uint32_t) 32);
        else
            pref_n_per_warp = std::min(pref_n_per_warp, pref_n_per_block);
    }

    if (k <= 128)
    {
        pref_k_slice_size = 128;
        pref_k_slice_count = 1;
        pref_k_split_count = 1;
        pref_enable_k_dynamic_offset = false;
    }
    else if (m >= 768)
    {
        pref_k_slice_size = 256;
        pref_k_slice_count = 1;
        pref_k_split_count = 1;
        pref_enable_k_dynamic_offset = (k > 512);
    }
    else if (m >= 256)
    {
        pref_k_slice_size = 256;
        pref_k_slice_count = 1;
        pref_k_split_count = (k >= 4096) ? 2 : 1;
        pref_enable_k_dynamic_offset = (k >= 4096);
    }
    else if (m >= 128)
    {
        pref_k_slice_size = (k >= 4096) ? 256 : 128;
        pref_k_slice_count = (k >= 4096) ? 2 : 2;
        pref_k_split_count = (k >= 4096) ? 2 : 1;
        pref_enable_k_dynamic_offset = false;
    }
    else if (m >= 96)
    {
        pref_k_slice_size = (k >= 4096) ? 256 : 128;
        pref_k_slice_count = (k >= 4096) ? 2 : 2;
        pref_k_split_count = (k >= 4096) ? 4 : 1;
        pref_enable_k_dynamic_offset = false;
    }
    else if (m >= 64)
    {
        pref_k_slice_size = (k >= 4096) ? 256 : 128;
        pref_k_slice_count = (k >= 4096) ? 2 : 2;
        pref_k_split_count = (k >= 4096) ? 4 : 1;
        pref_enable_k_dynamic_offset = false;
    }
    else if (m >= 48)
    {
        pref_k_slice_size = 256;
        pref_k_slice_count = (k >= 4096) ? 4 : 2;
        pref_k_split_count = (k >= 4096) ? 2 : 1;
        pref_enable_k_dynamic_offset = false;
    }
    else if (m >= 32)
    {
        pref_k_slice_size = 256;
        pref_k_slice_count = (k >= 4096) ? 4 : 2;
        pref_k_split_count = (k >= 4096) ? 2 : 1;
        pref_enable_k_dynamic_offset = false;
    }
    else if (m >= 24)
    {
        pref_k_slice_size = 256;
        pref_k_slice_count = (k >= 4096) ? 4 : 2;
        pref_k_split_count = (k >= 4096) ? 2 : 1;
        pref_enable_k_dynamic_offset = false;
    }
    else if (m >= 16)
    {
        pref_k_slice_size = 256;
        pref_k_slice_count = (k >= 4096) ? 4 : 2;
        pref_k_split_count = (k >= 4096) ? 2 : 1;
        pref_enable_k_dynamic_offset = false;
    }
    else if (m >= 8)
    {
        pref_k_slice_size = 256;
        pref_k_slice_count = (k >= 4096) ? 4 : 2;
        pref_k_split_count = 1;
        pref_enable_k_dynamic_offset = false;
    }
    else
    {
        pref_k_slice_size = 256;
        pref_k_slice_count = (k >= 4096) ? 4 : 2;
        pref_k_split_count = 1;
        pref_enable_k_dynamic_offset = false;
    }

    auto is_perfect_match = [&](Config const& c) -> bool
    {
        return c.m_per_block == pref_m_per_block && c.n_per_block == pref_n_per_block
            && c.m_per_warp == pref_m_per_warp && c.n_per_warp == pref_n_per_warp
            && c.grid_layout == pref_grid_layout && c.n_block_swizzel_mask == pref_n_block_swizzel_mask
            && c.k_split_count == pref_k_split_count && c.k_slice_size == pref_k_slice_size
            && c.k_slice_count == pref_k_slice_count
            && c.enable_k_dynamic_offset == (uint32_t) pref_enable_k_dynamic_offset;
    };

    auto hash = Hash<Config>();
    auto is_better = [&](Config const& ca, Config const& cb) -> bool
    {
        if (ca.m_per_block != cb.m_per_block)
        {
            bool ca_le_m = (ca.m_per_block <= m || (ca.m_per_block == 8 && m < 8));
            bool cb_le_m = (cb.m_per_block <= m || (cb.m_per_block == 8 && m < 8));
            if (ca_le_m != cb_le_m)
                return ca_le_m;
            int32_t ca_diff = (int32_t) ca.m_per_block - (int32_t) pref_m_per_block;
            int32_t cb_diff = (int32_t) cb.m_per_block - (int32_t) pref_m_per_block;
            if (ca_diff < 0)
                ca_diff = -ca_diff;
            if (cb_diff < 0)
                cb_diff = -cb_diff;
            return ca_diff < cb_diff;
        }
        bool ca_n_block_match = (ca.n_per_block == pref_n_per_block);
        bool cb_n_block_match = (cb.n_per_block == pref_n_per_block);
        if (ca_n_block_match != cb_n_block_match)
            return ca_n_block_match;
        bool ca_m_warp_match = (ca.m_per_warp == pref_m_per_warp);
        bool cb_m_warp_match = (cb.m_per_warp == pref_m_per_warp);
        if (ca_m_warp_match != cb_m_warp_match)
            return ca_m_warp_match;
        bool ca_n_warp_match = (ca.n_per_warp == pref_n_per_warp);
        bool cb_n_warp_match = (cb.n_per_warp == pref_n_per_warp);
        if (ca_n_warp_match != cb_n_warp_match)
            return ca_n_warp_match;
        bool ca_ksplit_match = (ca.k_split_count == pref_k_split_count);
        bool cb_ksplit_match = (cb.k_split_count == pref_k_split_count);
        if (ca_ksplit_match != cb_ksplit_match)
            return ca_ksplit_match;
        bool ca_kslice_match = (ca.k_slice_size == pref_k_slice_size && ca.k_slice_count == pref_k_slice_count);
        bool cb_kslice_match = (cb.k_slice_size == pref_k_slice_size && cb.k_slice_count == pref_k_slice_count);
        if (ca_kslice_match != cb_kslice_match)
            return ca_kslice_match;
        bool ca_grid_match = (ca.grid_layout == pref_grid_layout);
        bool cb_grid_match = (cb.grid_layout == pref_grid_layout);
        if (ca_grid_match != cb_grid_match)
            return ca_grid_match;
        bool ca_swizzle_match = (ca.n_block_swizzel_mask == pref_n_block_swizzel_mask);
        bool cb_swizzle_match = (cb.n_block_swizzel_mask == pref_n_block_swizzel_mask);
        if (ca_swizzle_match != cb_swizzle_match)
            return ca_swizzle_match;
        bool ca_dyn_match = (ca.enable_k_dynamic_offset == (uint32_t) pref_enable_k_dynamic_offset);
        bool cb_dyn_match = (cb.enable_k_dynamic_offset == (uint32_t) pref_enable_k_dynamic_offset);
        if (ca_dyn_match != cb_dyn_match)
            return ca_dyn_match;
        if (ca.n_per_block != cb.n_per_block)
            return ca.n_per_block > cb.n_per_block;
        if (ca.k_slice_size != cb.k_slice_size)
            return ca.k_slice_size > cb.k_slice_size;
        if (ca.m_per_warp != cb.m_per_warp)
            return ca.m_per_warp > cb.m_per_warp;
        if (ca.n_per_warp != cb.n_per_warp)
            return ca.n_per_warp > cb.n_per_warp;
        if (ca.k_slice_count != cb.k_slice_count)
            return ca.k_slice_count > cb.k_slice_count;
        if (ca.k_split_count != cb.k_split_count)
            return ca.k_split_count > cb.k_split_count;
        return hash(ca) < hash(cb);
    };

    std::pair<GEMM, Config> fallback;
    for (auto const& [cfg, gemm] : gemm_map)
    {
        if (cfg.is_ok(m, n, k))
        {
            if (fallback.first == nullptr || is_better(cfg, fallback.second))
            {
                fallback = {gemm, cfg};
                if (is_perfect_match(cfg))
                {
                    break;
                }
            }
        }
    }
    if (fallback.first == nullptr)
    {
        fprintf(stderr,
            "%s:%d, %s, M = %u, N = %u, K = %u, "
            "no valid fallback config found\n",
            __FILE__, __LINE__, __func__, m, n, k);
        throw std::runtime_error("no valid fallback config found, M=" + std::to_string(m) + ", N=" + std::to_string(n)
            + ", K=" + std::to_string(k));
    }
    return fallback;
}

size_t Dispatcher::Config::ksplit_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const
{
    size_t bytes = k_split_count > 1 ? (k_split_count * size_t(m) * n * sizeof(float)) : 0;
    return (bytes + 127) / 128 * 128;
}

size_t Dispatcher::Config::a_k_padding_zero_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const
{
    if (is_aligned_k(k) || is_support_padding_zero(k) == false)
    {
        return 0;
    }
    uint32_t aligned_k = get_aligned_k(k);
    return size_t(m) * aligned_k;
}

size_t Dispatcher::Config::b_k_padding_zero_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const
{
    if (is_aligned_k(k) || is_support_padding_zero(k) == false)
    {
        return 0;
    }
    uint32_t aligned_k = get_aligned_k(k);
    return size_t(n) * aligned_k;
}

size_t Dispatcher::Config::total_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const
{
    return ksplit_workspace_bytes(m, n, k) + a_k_padding_zero_workspace_bytes(m, n, k)
        + b_k_padding_zero_workspace_bytes(m, n, k);
}

size_t Dispatcher::Config::ksplit_workspace_offset(uint32_t m, uint32_t n, uint32_t k) const
{
    return 0;
}

size_t Dispatcher::Config::a_k_padding_zero_workspace_offset(uint32_t m, uint32_t n, uint32_t k) const
{
    return ksplit_workspace_bytes(m, n, k);
}

size_t Dispatcher::Config::b_k_padding_zero_workspace_offset(uint32_t m, uint32_t n, uint32_t k) const
{
    return ksplit_workspace_bytes(m, n, k) + a_k_padding_zero_workspace_bytes(m, n, k);
}

bool Dispatcher::Config::is_ok(uint32_t m, uint32_t n, uint32_t k, std::string* reason) const
{
    if (!m || !n || !k || !m_per_block || !n_per_block || !k_slice_size || !k_slice_count || !k_split_count ||
        n % 4 != 0 || k % 4 != 0)
    {
        if (reason)
        {
            std::stringstream ss;
            ss << "N and K must be divisible by 4, but got N=" << n << ", K=" << k
               << " , config=" << to_string(true);
            *reason = ss.str();
        }
        return false;
    }

    if (is_aligned_k(k) == false && enable_k_epilogue() == false)
    {
        std::string sub_reason;
        if (is_support_padding_zero(k, &sub_reason) == false)
        {
            if (reason)
            {
                std::stringstream ss;
                ss << "K is unaligned, K=" << k << ", and this config not support unaligned k, " << sub_reason
                   << " , config=" << to_string(true);
                *reason = ss.str();
            }
            return false;
        }
        k = get_aligned_k(k);
    }
    if (k % 128 != 0 && (enable_k_epilogue() == false || is_aligned_k(k) == true))
    {
        if (reason)
        {
            std::stringstream ss;
            ss << "K must be divisible by 128, but got K=" << k
               << " , config=" << to_string(true);
            *reason = ss.str();
        }
        return false;
    }
    if (k_slice_size % 128 != 0)
    {
        if (reason)
        {
            std::stringstream ss;
            ss << "k_slice_size must be divisible by 128, but got k_slice_size=" << k_slice_size
               << " , config=" << to_string(true);
            *reason = ss.str();
        }
        return false;
    }
    if ((k_slice_size * k_slice_count) % 128 != 0 && (k_slice_size * k_slice_count) % k != 0)
    {
        if (reason)
        {
            std::stringstream ss;
            ss << "ASYNC_LOAD_K_SIZE is worst, K=" << k << ", K_SLICE_COUNT=" << k_slice_count
               << ", K_SLICE_SIZE=" << k_slice_size << " , config=" << to_string(true);
            *reason = ss.str();
        }
        return false;
    }
    if (k % (k_slice_size * k_slice_count) != 0 && (enable_k_epilogue() == false || is_aligned_k(k) == true))
    {
        if (reason)
        {
            std::stringstream ss;
            ss << "K must be divisible by K_SLICE_SIZE * K_SLICE_COUNT, but got K=" << k
               << ", K_SLICE_COUNT=" << k_slice_count << ", K_SLICE_SIZE=" << k_slice_size
               << " , config=" << to_string(true);
            *reason = ss.str();
        }
        return false;
    }
    const auto k_chunk = k_slice_size * k_slice_count;
    if (k / k_chunk + (k % k_chunk != 0) < k_split_count)
    {
        if (reason)
        {
            std::stringstream ss;
            ss << "K_SPLIT_COUNT is too large, K=" << k << ", K_SLICE_COUNT=" << k_slice_count
               << ", K_SLICE_SIZE=" << k_slice_size << ", K_SPLIT_COUNT=" << k_split_count
               << " , config=" << to_string(true);
            *reason = ss.str();
        }
        return false;
    }
    const uint32_t grid_y_size = grid_layout ? m : n;
    const uint32_t grid_y_tile = grid_layout ? m_per_block : n_per_block;
    if ((uint64_t(grid_y_size) + grid_y_tile - 1) / grid_y_tile > 65535 || k_split_count > 65535)
    {
        if (reason)
            *reason = "shape exceeds CUDA grid dimensions";
        return false;
    }
    if (total_workspace_bytes(m, n, k) > Dispatcher::MAX_WORKSPACE_BYTES)
    {
        if (reason)
        {
            std::stringstream ss;
            ss << "Workspace is too large, M=" << m << ", N=" << n << ", K_SPLIT_COUNT=" << k_split_count
               << " , config=" << to_string(true);
            *reason = ss.str();
        }
        return false;
    }
    return true;
}

uint32_t Dispatcher::get_padding_zero_row_per_group(uint32_t ori_col)
{
    auto cal = [](uint32_t N)
    {
        uint32_t x = 1;
        while (N * x % 128)
        {
            x += 1;
        }
        return x;
    };
    return cal(ori_col);
}

size_t Dispatcher::get_padding_zero_sm_bytes(uint32_t ori_col)
{
    auto row_per_group = get_padding_zero_row_per_group(ori_col);
    return (size_t(row_per_group) * ori_col + 128 - 1) / 128 * 128 + 128;
}

bool Dispatcher::is_support_padding_zero(uint32_t ori_col, uint32_t padding_col, std::string* reason)
{
    if (padding_col <= ori_col)
    {
        std::stringstream ss;
        ss << "padding_col must GT ori_col, ori_col=" << ori_col << ", padding_col=" << padding_col;
        if (reason)
        {
            *reason = ss.str();
        }
        return false;
    }

    if (ori_col % 4)
    {
        std::stringstream ss;
        ss << "ori_col must be divisible by 4, ori_col=" << ori_col;
        if (reason)
        {
            *reason = ss.str();
        }
        return false;
    }

    if (ori_col % 128 == 0)
    {
        std::stringstream ss;
        ss << "ori_col must not be divisible by 128, ori_col=" << ori_col;
        if (reason)
        {
            *reason = ss.str();
        }
        return false;
    }

    if (padding_col % 128 != 0)
    {
        std::stringstream ss;
        ss << "padding_col must be divisible by 128, padding_col=" << padding_col;
        if (reason)
        {
            *reason = ss.str();
        }
        return false;
    }

    const size_t sm_bytes = get_padding_zero_sm_bytes(ori_col);
    if (sm_bytes > 128 * 1024)
    {
        std::stringstream ss;
        ss << "sm_bytes is too large, ori_col=" << ori_col << ", padding_col=" << padding_col;
        if (reason)
        {
            *reason = ss.str();
        }
        return false;
    }

    return true;
}

} // namespace mygemm
} // namespace deepseek_gemm
