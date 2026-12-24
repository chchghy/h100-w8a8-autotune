#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>

namespace deepseek_gemm
{
namespace mygemm
{

#define DEEPSEEK_MYGEMM_ENABLE_K_EPILOGUE(M_PER_BLOCK)                                                                \
    {                                                                                                                  \
        if (M_PER_BLOCK < 32)                                                                                          \
        {                                                                                                              \
            return true;                                                                                               \
        }                                                                                                              \
        return false;                                                                                                  \
    }

template <uint32_t _K_SPLIT_COUNT, uint32_t _K_SLICE_COUNT, bool _ENABLE_K_DYNAMIC_OFFSET,
    uint32_t _K_SLICE_SIZE>
struct PER_CHANNEL_GEMM_K_ARGS
{
    static constexpr uint32_t K_SPLIT_COUNT = _K_SPLIT_COUNT;
    static constexpr uint32_t K_SLICE_COUNT = _K_SLICE_COUNT;
    static constexpr bool ENABLE_K_DYNAMIC_OFFSET = _ENABLE_K_DYNAMIC_OFFSET;
    static constexpr uint32_t K_SLICE_SIZE = _K_SLICE_SIZE;
};

template <uint32_t M_PER_BLOCK, uint32_t N_PER_BLOCK, uint32_t M_PER_WARP, uint32_t N_PER_WARP,
    uint32_t GRID_LAYOUT, uint32_t N_BLOCK_SWIZZEL_MASK, typename K_ARGS>
void int8_gemm_perchannel_quant(void* workspace, void const* A_ptr, void const* SFA_ptr, void const* B_ptr,
    void const* SFB_ptr, void* C_ptr, int M, int N, int K, cudaStream_t stream);

template <uint32_t BLOCK_TILE_SIZE, uint32_t THREAD_TILE_SIZE>
void reduce_sum(void* result, void const* vectors, uint32_t batch, size_t size, cudaStream_t stream);

void padding_zero(int8_t* dst, int8_t const* src, uint32_t M, uint32_t dst_N, uint32_t src_N, cudaStream_t stream);

class Dispatcher
{
    void init() {}

    void init_in_code_gen();

public:
    Dispatcher()
    {
        init();
        init_in_code_gen();
    }

    static Dispatcher& Instance()
    {
        static Dispatcher instance;
        return instance;
    }

    template <typename C>
    struct Equal
    {
        bool operator()(C const& lhs, C const& rhs) const
        {
            return memcmp(&lhs, &rhs, sizeof(C)) == 0;
        }
    };

    template <typename C>
    struct Hash
    {
        size_t operator()(C const& config) const
        {
            std::string_view v((char*) &config, sizeof(config));
            auto hash = std::hash<std::string_view>();
            return hash(v);
        }
    };

    struct Config
    {
        uint32_t m_per_block;
        uint32_t n_per_block;
        uint32_t m_per_warp;
        uint32_t n_per_warp;
        uint32_t grid_layout;
        uint32_t n_block_swizzel_mask;
        uint32_t k_split_count;
        uint32_t k_slice_count;
        uint32_t enable_k_dynamic_offset;
        uint32_t k_slice_size;

        template <uint32_t _M_PER_BLOCK, uint32_t _N_PER_BLOCK, uint32_t _M_PER_WARP,
            uint32_t _N_PER_WARP, uint32_t _GRID_LAYOUT, uint32_t _N_BLOCK_SWIZZEL_MASK, typename K_ARGS>
        static Dispatcher::Config create()
        {
            return Dispatcher::Config{
                _M_PER_BLOCK,
                _N_PER_BLOCK,
                _M_PER_WARP,
                _N_PER_WARP,
                _GRID_LAYOUT,
                _N_BLOCK_SWIZZEL_MASK,
                K_ARGS::K_SPLIT_COUNT,
                K_ARGS::K_SLICE_COUNT,
                K_ARGS::ENABLE_K_DYNAMIC_OFFSET,
                K_ARGS::K_SLICE_SIZE,
            };
        }

        std::string to_string(bool with_name = false) const
        {
            std::stringstream ss;
#define FIELD(f)                                                                                                       \
    if (with_name)                                                                                                     \
        ss << #f << "=";                                                                                               \
    ss << f << " ";
            FIELD(m_per_block)
            FIELD(n_per_block)
            FIELD(m_per_warp)
            FIELD(n_per_warp)
            FIELD(grid_layout)
            FIELD(n_block_swizzel_mask)
            FIELD(k_split_count)
            FIELD(k_slice_count)
            FIELD(enable_k_dynamic_offset)
            FIELD(k_slice_size)
#undef FIELD
            auto s = ss.str();
            if (!s.empty())
            {
                s.pop_back();
            }
            return s;
        }

        size_t ksplit_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const;

        size_t a_k_padding_zero_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const;

        size_t b_k_padding_zero_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const;

        size_t total_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const;

        size_t ksplit_workspace_offset(uint32_t m, uint32_t n, uint32_t k) const;

        size_t a_k_padding_zero_workspace_offset(uint32_t m, uint32_t n, uint32_t k) const;

        size_t b_k_padding_zero_workspace_offset(uint32_t m, uint32_t n, uint32_t k) const;

        bool is_ok(uint32_t m, uint32_t n, uint32_t k, std::string* reason = nullptr) const;

        bool is_aligned_k(uint32_t k) const
        {
            if (k % 128 == 0)
            {
                return true;
            }
            if (k_slice_size * k_slice_count == k)
            {
                return true;
            }
            return false;
        }

        uint32_t get_aligned_k(uint32_t k) const
        {
            if (is_aligned_k(k))
            {
                return k;
            }
            return (k + 127) / 128 * 128;
        }

        bool is_support_padding_zero(uint32_t k, std::string* reason = nullptr) const
        {
            uint32_t aligned_k = get_aligned_k(k);
            return Dispatcher::is_support_padding_zero(k, aligned_k, reason);
        }

        bool enable_k_epilogue() const
        {
            DEEPSEEK_MYGEMM_ENABLE_K_EPILOGUE(m_per_block);
        }

    };

    static uint32_t get_padding_zero_row_per_group(uint32_t ori_col);

    static size_t get_padding_zero_sm_bytes(uint32_t ori_col);

    static bool is_support_padding_zero(uint32_t ori_col, uint32_t padding_col, std::string* reason = nullptr);

    using REDUCE = void (*)(void*, void const*, uint32_t, size_t, cudaStream_t stream);

    struct ReduceConfig
    {
        uint32_t block_tile_size;
        uint32_t thread_tile_size;

        std::string to_string() const
        {
            std::stringstream ss;
            ss << block_tile_size << " " << thread_tile_size;
            return ss.str();
        }
    };

    using REDUCE_MAP = std::unordered_map<ReduceConfig, REDUCE, Hash<ReduceConfig>, Equal<ReduceConfig>>;

    const REDUCE_MAP& reduces() const
    {
        return reduce_map;
    }

    REDUCE reduce(ReduceConfig const& config) const
    {
        auto iter = reduce_map.find(config);
        if (iter == reduce_map.end())
        {
            return nullptr;
        }
        return iter->second;
    }

    struct BestReduceKey
    {
        uint32_t m;
        uint32_t n;
        uint32_t k_split;
    };

    using BEST_REDUCE_MAP = std::unordered_map<BestReduceKey, REDUCE, Hash<BestReduceKey>, Equal<BestReduceKey>>;

    REDUCE get_best_reduce(uint32_t m, uint32_t n, uint32_t k_split);

    struct BestGemmConfig
    {
        uint32_t n;
        uint32_t k;
    };

    using GEMM = void (*)(void* workspace, void const* A_ptr, void const* SFA_ptr, void const* B_ptr,
        void const* SFB_ptr, void* C_ptr, int M, int N, int K, cudaStream_t stream);

    using BEST_GEMM_MAP = std::unordered_map<BestGemmConfig, std::map<uint32_t, std::pair<GEMM, Config>>,
        Hash<BestGemmConfig>, Equal<BestGemmConfig>>;

    using GEMM_MAP = std::unordered_map<Config, GEMM, Hash<Config>, Equal<Config>>;

    const GEMM_MAP& gemms() const
    {
        return gemm_map;
    }

    GEMM gemm(Config const& config) const
    {
        auto iter = gemm_map.find(config);
        if (iter == gemm_map.end())
        {
            return nullptr;
        }
        return iter->second;
    }

    std::pair<GEMM, Config> get_best_gemm(uint32_t m, uint32_t n, uint32_t k) const;

    std::pair<GEMM, Config> get_fallback_gemm(uint32_t m, uint32_t n, uint32_t k) const;

    std::string get_best_config_log(uint32_t m, uint32_t n, uint32_t k) const;

    cudaError_t dispatch_gemm(void* workspace, void* d_A, void* d_AS, void* d_B, void* d_BS, void* d_C, uint32_t M,
        uint32_t N, uint32_t K, cudaStream_t stream) const;

    cudaError_t dispatch_gemm(void* workspace, void* A_ptr, void* B_ptr, void* C_ptr, void* SFA_ptr, void* SFB_ptr,
        int m, int n, int k, cudaStream_t stream) const;

    cudaError_t dispatch_fallback_gemm(void* workspace, void* d_A, void* d_AS, void* d_B, void* d_BS, void* d_C,
        uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) const;

    cudaError_t dispatch_fallback_gemm(void* workspace, void* A_ptr, void* B_ptr, void* C_ptr, void* SFA_ptr,
        void* SFB_ptr, int m, int n, int k, cudaStream_t stream) const;

    bool is_support_gemm(uint32_t m, uint32_t n, uint32_t k) const;

    size_t get_gemm_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const;

    size_t get_fallback_gemm_workspace_bytes(uint32_t m, uint32_t n, uint32_t k) const;

    static constexpr size_t MAX_WORKSPACE_BYTES = 1 << 30;

private:
    GEMM_MAP gemm_map;
    BEST_GEMM_MAP best_gemm_map;
    static thread_local BEST_GEMM_MAP fallback_gemm_map;
    REDUCE_MAP reduce_map;
    BEST_REDUCE_MAP best_reduce_map;
};

} // namespace mygemm
} // namespace deepseek_gemm
