#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace
{
constexpr int kThreads = 128;
constexpr int kWarp = 32;
constexpr int kMaxM = 16;
constexpr int kMaxSafeK = std::numeric_limits<int32_t>::max() / (128 * 128);

template <int K_WORDS>
__device__ __forceinline__ void load_pack(int8_t const* address, int32_t (&words)[K_WORDS])
{
    if constexpr (K_WORDS == 1)
    {
        words[0] = *reinterpret_cast<int32_t const*>(address);
    }
    else if constexpr (K_WORDS == 2)
    {
        int2 const value = *reinterpret_cast<int2 const*>(address);
        words[0] = value.x;
        words[1] = value.y;
    }
    else
    {
        static_assert(K_WORDS == 4);
        int4 const value = *reinterpret_cast<int4 const*>(address);
        words[0] = value.x;
        words[1] = value.y;
        words[2] = value.z;
        words[3] = value.w;
    }
}

template <int M_TILE, int N_PER_WARP, int K_WORDS>
__global__ __launch_bounds__(kThreads) void smallm_dp4a_kernel(int m, int n, int k,
    int8_t const* a, float const* sfa, int8_t const* b, float const* sfb, __nv_bfloat16* c)
{
    int const warp = threadIdx.x / kWarp;
    int const lane = threadIdx.x % kWarp;
    int const m_start = static_cast<int>(blockIdx.y) * M_TILE;
    int const n_start = (static_cast<int>(blockIdx.x) * (kThreads / kWarp * N_PER_WARP))
        + warp * N_PER_WARP;
    int32_t accum[M_TILE][N_PER_WARP]{};
    constexpr int kKPerLoop = kWarp * K_WORDS * 4;

    for (int k_start = 0; k_start < k; k_start += kKPerLoop)
    {
        int32_t a_words[M_TILE][K_WORDS];
        int32_t b_words[N_PER_WARP][K_WORDS];
        int const k_offset = k_start + lane * (K_WORDS * 4);
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi)
        {
            int const global_m = m_start + mi;
            if (global_m < m && k_offset < k)
                load_pack<K_WORDS>(a + static_cast<size_t>(global_m) * k + k_offset, a_words[mi]);
            else
            {
#pragma unroll
                for (int word = 0; word < K_WORDS; ++word)
                    a_words[mi][word] = 0;
            }
        }
#pragma unroll
        for (int ni = 0; ni < N_PER_WARP; ++ni)
        {
            int const global_n = n_start + ni;
            if (global_n < n && k_offset < k)
                load_pack<K_WORDS>(b + static_cast<size_t>(global_n) * k + k_offset, b_words[ni]);
            else
            {
#pragma unroll
                for (int word = 0; word < K_WORDS; ++word)
                    b_words[ni][word] = 0;
            }
        }
#pragma unroll
        for (int mi = 0; mi < M_TILE; ++mi)
        {
#pragma unroll
            for (int ni = 0; ni < N_PER_WARP; ++ni)
#pragma unroll
                for (int word = 0; word < K_WORDS; ++word)
                    accum[mi][ni] = __dp4a(a_words[mi][word], b_words[ni][word], accum[mi][ni]);
        }
    }

#pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi)
    {
#pragma unroll
        for (int ni = 0; ni < N_PER_WARP; ++ni)
        {
            int32_t sum = accum[mi][ni];
            for (int offset = kWarp / 2; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, offset);

            int const global_m = m_start + mi;
            int const global_n = n_start + ni;
            if (lane == 0 && global_m < m && global_n < n)
            {
                float const scaled = (static_cast<float>(sum) * sfa[global_m]) * sfb[global_n];
                c[static_cast<size_t>(global_m) * n + global_n] = __float2bfloat16_rn(scaled);
            }
        }
    }
}

bool valid_config(int mode)
{
    int const k_words = mode < 1000 ? 1 : mode < 2000 ? 2 : mode < 3000 ? 4 : 0;
    int const payload = mode < 1000 ? mode : mode % 1000;
    int const m_tile = payload / 16;
    int const n_per_warp = payload % 16;
    return (k_words == 1 || k_words == 2 || k_words == 4)
        && (m_tile == 1 || m_tile == 2 || m_tile == 4 || m_tile == 8 || m_tile == 16)
        && (n_per_warp == 1 || n_per_warp == 2 || n_per_warp == 4 || n_per_warp == 8);
}

bool valid_shape(int mode, int m, int n, int k)
{
    if (!valid_config(mode) || m <= 0 || m > kMaxM || n <= 0 || k <= 0 || k > kMaxSafeK || k % 128)
        return false;

    int const payload = mode < 1000 ? mode : mode % 1000;
    int const m_tile = payload / 16;
    int padded_m = 1;
    while (padded_m < m)
        padded_m <<= 1;
    return m_tile <= padded_m;
}

template <int M_TILE, int K_WORDS>
int launch_n(int n_per_warp, int m, int n, int k, int8_t const* a, float const* sfa,
    int8_t const* b, float const* sfb, __nv_bfloat16* c, cudaStream_t stream)
{
    dim3 const grid((n + (kThreads / kWarp * n_per_warp) - 1)
            / (kThreads / kWarp * n_per_warp),
        (m + M_TILE - 1) / M_TILE);
    switch (n_per_warp)
    {
    case 1: smallm_dp4a_kernel<M_TILE, 1, K_WORDS><<<grid, kThreads, 0, stream>>>(m,n,k,a,sfa,b,sfb,c); break;
    case 2: smallm_dp4a_kernel<M_TILE, 2, K_WORDS><<<grid, kThreads, 0, stream>>>(m,n,k,a,sfa,b,sfb,c); break;
    case 4: smallm_dp4a_kernel<M_TILE, 4, K_WORDS><<<grid, kThreads, 0, stream>>>(m,n,k,a,sfa,b,sfb,c); break;
    case 8: smallm_dp4a_kernel<M_TILE, 8, K_WORDS><<<grid, kThreads, 0, stream>>>(m,n,k,a,sfa,b,sfb,c); break;
    default: return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

template <int M_TILE>
int launch_k(int k_words, int n_per_warp, int m, int n, int k, int8_t const* a, float const* sfa,
    int8_t const* b, float const* sfb, __nv_bfloat16* c, cudaStream_t stream)
{
    switch (k_words)
    {
    case 1: return launch_n<M_TILE, 1>(n_per_warp,m,n,k,a,sfa,b,sfb,c,stream);
    case 2: return launch_n<M_TILE, 2>(n_per_warp,m,n,k,a,sfa,b,sfb,c,stream);
    case 4: return launch_n<M_TILE, 4>(n_per_warp,m,n,k,a,sfa,b,sfb,c,stream);
    default: return static_cast<int>(cudaErrorInvalidValue);
    }
}
}

extern "C" int mygemm_smallm_dp4a_supports(int mode, int m, int n, int k)
{
    return valid_shape(mode, m, n, k) ? 1 : 0;
}

extern "C" int mygemm_smallm_dp4a_run(int mode, int m, int n, int k,
    void const* a, void const* sfa, void const* b, void const* sfb, void* c, void* stream)
{
    if (!valid_shape(mode, m, n, k) || !a || !sfa || !b || !sfb || !c)
        return static_cast<int>(cudaErrorInvalidValue);

    int const k_words = mode < 1000 ? 1 : mode < 2000 ? 2 : 4;
    int const payload = mode < 1000 ? mode : mode % 1000;
    int const m_tile = payload / 16;
    int const n_per_warp = payload % 16;
    auto const* a_ptr = static_cast<int8_t const*>(a);
    auto const* sfa_ptr = static_cast<float const*>(sfa);
    auto const* b_ptr = static_cast<int8_t const*>(b);
    auto const* sfb_ptr = static_cast<float const*>(sfb);
    auto* c_ptr = static_cast<__nv_bfloat16*>(c);
    auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);

    switch (m_tile)
    {
    case 1: return launch_k<1>(k_words,n_per_warp,m,n,k,a_ptr,sfa_ptr,b_ptr,sfb_ptr,c_ptr,cuda_stream);
    case 2: return launch_k<2>(k_words,n_per_warp,m,n,k,a_ptr,sfa_ptr,b_ptr,sfb_ptr,c_ptr,cuda_stream);
    case 4: return launch_k<4>(k_words,n_per_warp,m,n,k,a_ptr,sfa_ptr,b_ptr,sfb_ptr,c_ptr,cuda_stream);
    case 8: return launch_k<8>(k_words,n_per_warp,m,n,k,a_ptr,sfa_ptr,b_ptr,sfb_ptr,c_ptr,cuda_stream);
    case 16: return launch_k<16>(k_words,n_per_warp,m,n,k,a_ptr,sfa_ptr,b_ptr,sfb_ptr,c_ptr,cuda_stream);
    default: return static_cast<int>(cudaErrorInvalidValue);
    }
}
