#pragma once

#include "int8_gemm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace deepseek_gemm::mygemm
{
template <uint32_t BLOCK_TILE_SIZE, uint32_t THREAD_TILE_SIZE, bool SIZE_IS_ALIGNED>
__global__ void reduce_sum(__nv_bfloat16* result, float const* vectors, uint32_t batch, size_t size)
{
    constexpr uint32_t THREADS_PER_BLOCK = BLOCK_TILE_SIZE / THREAD_TILE_SIZE;
    constexpr uint32_t THREADS_PER_WARP = 32;
    constexpr uint32_t WARPS_PER_BLOCK = THREADS_PER_BLOCK / THREADS_PER_WARP;
    constexpr uint32_t WARP_TILE_SIZE = THREADS_PER_WARP * THREAD_TILE_SIZE;
    static_assert(THREADS_PER_BLOCK == 128);

    const uint32_t warp_id = threadIdx.x / THREADS_PER_WARP;
    const uint32_t lane_id = threadIdx.x % THREADS_PER_WARP;
    size_t offset = size_t(blockIdx.x) * BLOCK_TILE_SIZE + size_t(warp_id) * WARP_TILE_SIZE + lane_id;
    offset = offset < size ? offset : size;
    size_t remain = size - offset < BLOCK_TILE_SIZE ? size - offset : BLOCK_TILE_SIZE;
    vectors += offset;

    float sum[THREAD_TILE_SIZE] = {0};

    for (uint32_t bidx = 0; bidx < batch; ++bidx)
    {
#pragma unroll
        for (uint32_t idx = 0; idx < THREAD_TILE_SIZE; ++idx)
        {
            if constexpr (SIZE_IS_ALIGNED)
            {
                sum[idx] += vectors[size_t(bidx) * size + size_t(idx) * THREADS_PER_WARP];
            }
            else if (size_t(idx) * THREADS_PER_WARP < remain)
            {
                sum[idx] += vectors[size_t(bidx) * size + size_t(idx) * THREADS_PER_WARP];
            }
            else
            {
                break;
            }
        }
    }

    __shared__ __nv_bfloat16 shared_memory_buffer[WARPS_PER_BLOCK * WARP_TILE_SIZE];

    __nv_bfloat16* bf16_sts = &shared_memory_buffer[warp_id * WARP_TILE_SIZE + lane_id];

    for (uint32_t idx = 0; idx < THREAD_TILE_SIZE; ++idx)
    {
        bf16_sts[idx * THREADS_PER_WARP] = __float2bfloat16_rn(sum[idx]);
    }

    static_assert(THREAD_TILE_SIZE % 2 == 0);
    __syncthreads();

    size_t output_offset = size_t(blockIdx.x) * BLOCK_TILE_SIZE
        + size_t(warp_id) * WARP_TILE_SIZE + size_t(lane_id) * 2;
    output_offset = output_offset < size ? output_offset : size;
    remain = size - output_offset < BLOCK_TILE_SIZE ? size - output_offset : BLOCK_TILE_SIZE;
    __nv_bfloat16* bf16_async_store = &shared_memory_buffer[warp_id * WARP_TILE_SIZE + lane_id * 2];
    auto* result_pairs = reinterpret_cast<__nv_bfloat162*>(result + output_offset);

#pragma unroll
    for (uint32_t i = 0; i < THREAD_TILE_SIZE; i += 2)
    {
        uint32_t idx = i * THREADS_PER_WARP;
        if constexpr (SIZE_IS_ALIGNED)
        {
            __nv_bfloat162 pair;
            pair.x = bf16_async_store[idx];
            pair.y = bf16_async_store[idx + 1];
            result_pairs[idx / 2] = pair;
        }
        else if (size_t(idx) + 1 < remain)
        {
            __nv_bfloat162 pair;
            pair.x = bf16_async_store[idx];
            pair.y = bf16_async_store[idx + 1];
            result_pairs[idx / 2] = pair;
        }
        else if (size_t(idx) < remain)
        {
            result[output_offset + idx] = bf16_async_store[idx];
        }
        else
        {
            break;
        }
    }
}

template <uint32_t BLOCK_TILE_SIZE, uint32_t THREAD_TILE_SIZE>
void reduce_sum(void* result, void const* vectors, uint32_t batch, size_t size, cudaStream_t stream)
{
    constexpr uint32_t THREADS_PER_BLOCK = 128;
    constexpr uint32_t BF16_PER_THREAD = THREAD_TILE_SIZE;
    constexpr uint32_t BF16_PER_BLOCK = BF16_PER_THREAD * THREADS_PER_BLOCK;

    if (size == 0)
        return;
    size_t block_count = (size - 1) / BF16_PER_BLOCK + 1;
    if (size % BF16_PER_BLOCK == 0)
    {
        reduce_sum<BF16_PER_BLOCK, BF16_PER_THREAD, true>
            <<<block_count, THREADS_PER_BLOCK, 0, stream>>>(static_cast<__nv_bfloat16*>(result),
                static_cast<float const*>(vectors), batch, size);
    }
    else
    {
        reduce_sum<BF16_PER_BLOCK, BF16_PER_THREAD, false>
            <<<block_count, THREADS_PER_BLOCK, 0, stream>>>(static_cast<__nv_bfloat16*>(result),
                static_cast<float const*>(vectors), batch, size);
    }
}

template <uint32_t THREADS_PER_BLOCK>
__global__ void padding_zero(int8_t* dst, int8_t const* src, uint32_t M, uint32_t dst_N, uint32_t src_N,
    uint32_t const m_groups_per_block, uint32_t const m_per_group)
{
    uint32_t m_offset = blockIdx.x * m_groups_per_block * m_per_group;
    M = min(m_groups_per_block * m_per_group, M - m_offset);
    src += m_offset * src_N;
    dst += m_offset * dst_N;
    uint32_t m_groups = (M + m_per_group - 1) / m_per_group;

    extern __shared__ uint32_t shared_words[];
    int8_t* data_buffer = reinterpret_cast<int8_t*>(shared_words);

    uint32_t const zero_offset = (m_per_group * src_N + 127) / 128 * 128;
    constexpr uint32_t zero_bytes = 128U;
    int8_t* zero_buffer = data_buffer + zero_offset;

    for (uint32_t offset = threadIdx.x * 4; offset < zero_bytes; offset += THREADS_PER_BLOCK * 4)
    {
        *reinterpret_cast<uint32_t*>(zero_buffer + offset) = 0U;
    }
    __syncthreads();

    for (uint32_t group_idx = 0; group_idx < m_groups; ++group_idx)
    {
        uint32_t const local_m = min(M, m_per_group);
        uint32_t const src_bytes = local_m * src_N;
        for (auto offset = threadIdx.x * 4; offset < src_bytes; offset += THREADS_PER_BLOCK * 4)
        {
            *reinterpret_cast<uint32_t*>(data_buffer + offset)
                = *reinterpret_cast<uint32_t const*>(src + offset);
        }
        __syncthreads();
        uint32_t const dst_bytes = local_m * dst_N;
        for (auto offset = threadIdx.x * 4; offset < dst_bytes; offset += THREADS_PER_BLOCK * 4)
        {
            int8_t* sm_ptr = (offset % dst_N < src_N) ? (data_buffer + offset - offset / dst_N * (dst_N - src_N))
                                                      : (zero_buffer + (threadIdx.x % 32) * 4);
            *reinterpret_cast<uint32_t*>(dst + offset) = *reinterpret_cast<uint32_t const*>(sm_ptr);
        }
        __syncthreads();
        src += m_per_group * src_N;
        dst += m_per_group * dst_N;
        M -= m_per_group;
    }
}

namespace gemm_cuda_detail
{

constexpr uint32_t WARP_SIZE = 32;
constexpr uint32_t MMA_MN = 8;
constexpr uint32_t MMA_K = 16;
constexpr uint32_t WORD_BYTES = sizeof(uint32_t);
constexpr uint32_t ASYNC_LOAD_SWIZZLE = 16;
constexpr uint32_t SHARED_ALIGNMENT = 128;
constexpr uint32_t REDUCE_SWIZZLE = 4;

template <uint32_t VALUE, uint32_t ALIGNMENT>
constexpr uint32_t align_up()
{
    static_assert(ALIGNMENT > 0);
    return (VALUE + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
}

// Match the mother kernel: use the largest whole number of warps whose 4-byte
// per-thread loads evenly divide the K tile (or whose aggregate is one K tile).
template <uint32_t MAX_WARPS, uint32_t K_TILE, uint32_t BYTES_PER_THREAD>
__host__ __device__ constexpr uint32_t get_async_warp_count()
{
    uint32_t thread_count = MAX_WARPS * WARP_SIZE;
    while (thread_count > 0)
    {
        const uint32_t bytes_per_ldg = thread_count * BYTES_PER_THREAD;
        if (K_TILE % bytes_per_ldg == 0 || bytes_per_ldg % K_TILE == 0)
            return thread_count / WARP_SIZE;
        thread_count -= WARP_SIZE;
    }
    return 0;
}

__device__ __forceinline__ void mma_s8(int32_t (&acc)[2], uint32_t a, uint32_t b)
{
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(acc[0]), "+r"(acc[1])
        : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t (&acc0)[2], int32_t (&acc1)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(acc0[0]), "+r"(acc0[1]), "+r"(acc1[0]), "+r"(acc1[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void load_ldmatrix_x4(uint32_t (&fragment)[4], int8_t const* smem)
{
    const uint32_t shared_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
        : "r"(shared_addr)
        : "memory");
}

__device__ __forceinline__ void load_ldmatrix_x2(uint32_t (&fragment)[2], int8_t const* smem)
{
    const uint32_t shared_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(fragment[0]), "=r"(fragment[1])
        : "r"(shared_addr)
        : "memory");
}

__device__ __forceinline__ void commit_async_loads()
{
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void wait_async_loads()
{
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

template <uint32_t ROWS, uint32_t K_TILE, uint32_t LOADER_WARPS>
__device__ __forceinline__ void load_matrix_tile(
    int8_t* smem, int8_t const* global, uint32_t row_start, uint32_t rows, uint32_t k_start, uint32_t K,
    bool use_cp_async)
{
    constexpr uint32_t BYTES_PER_THREAD = 4;
    constexpr uint32_t THREADS = LOADER_WARPS * WARP_SIZE;
    constexpr uint32_t BYTES_PER_ITERATION = THREADS * BYTES_PER_THREAD;
    static_assert(LOADER_WARPS > 0);
    static_assert((ROWS * K_TILE) % BYTES_PER_ITERATION == 0);
    constexpr uint32_t LOAD_COUNT = ROWS * K_TILE / BYTES_PER_ITERATION;

    if (threadIdx.x / WARP_SIZE < LOADER_WARPS)
    {
#pragma unroll
        for (uint32_t iteration = 0; iteration < LOAD_COUNT; ++iteration)
        {
            const uint32_t flat = iteration * BYTES_PER_ITERATION + threadIdx.x * BYTES_PER_THREAD;
            const uint32_t tile_row = flat / K_TILE;
            const uint32_t tile_col = flat % K_TILE;
            int8_t* const smem_dst = smem + tile_row * (K_TILE + ASYNC_LOAD_SWIZZLE) + tile_col;

            if (row_start + tile_row >= rows || k_start + tile_col >= K)
            {
                *reinterpret_cast<uint32_t*>(smem_dst) = 0;
            }
            else if (use_cp_async)
            {
                const uint32_t shared_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
                int8_t const* const global_src
                    = global + size_t(row_start + tile_row) * K + k_start + tile_col;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                    :
                    : "r"(shared_addr), "l"(global_src)
                    : "memory");
            }
            else
            {
                uint32_t packed = 0;
#pragma unroll
                for (uint32_t byte = 0; byte < BYTES_PER_THREAD; ++byte)
                {
                    const uint32_t global_k = k_start + tile_col + byte;
                    if (global_k < K)
                    {
                        const uint8_t value = static_cast<uint8_t>(
                            global[size_t(row_start + tile_row) * K + global_k]);
                        packed |= uint32_t(value) << (byte * 8);
                    }
                }
                *reinterpret_cast<uint32_t*>(smem_dst) = packed;
            }
        }
    }
}

template <uint32_t ROWS, uint32_t K_TILE, uint32_t THREADS_PER_BLOCK>
__device__ __forceinline__ void load_matrix_tile_16b(
    int8_t* smem, int8_t const* global, uint32_t row_start, uint32_t rows, uint32_t k_start, uint32_t K)
{
    static_assert(K_TILE % 16 == 0);
    static_assert(ASYNC_LOAD_SWIZZLE % 16 == 0);
    constexpr uint32_t BYTES_PER_COPY = 16;
    constexpr uint32_t BYTES_PER_ITERATION = THREADS_PER_BLOCK * BYTES_PER_COPY;
    constexpr uint32_t ROW_BYTES = K_TILE + ASYNC_LOAD_SWIZZLE;
    constexpr uint32_t TOTAL_BYTES = ROWS * K_TILE;
    constexpr uint32_t LOAD_COUNT = (TOTAL_BYTES + BYTES_PER_ITERATION - 1) / BYTES_PER_ITERATION;

    // Bounded flat assignment covers every 16-byte tile exactly, even when the
    // tile size is not divisible by the whole CTA's 16-byte transfer width.
#pragma unroll
    for (uint32_t iteration = 0; iteration < LOAD_COUNT; ++iteration)
    {
        const uint32_t flat = threadIdx.x * BYTES_PER_COPY + iteration * BYTES_PER_ITERATION;
        if (flat < TOTAL_BYTES)
        {
            const uint32_t tile_row = flat / K_TILE;
            const uint32_t tile_col = flat % K_TILE;
            const uint32_t global_row = row_start + tile_row;
            const uint32_t global_k = k_start + tile_col;
            int8_t* const smem_dst = smem + tile_row * ROW_BYTES + tile_col;

            // K and every split/dynamic offset are 16-byte aligned, so an end tile
            // is either fully in range or fully zero-filled.
            if (global_row >= rows || global_k >= K)
            {
                *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
            }
            else
            {
                const uint32_t shared_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
                int8_t const* const global_src = global + size_t(global_row) * K + global_k;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                    :
                    : "r"(shared_addr), "l"(global_src)
                    : "memory");
            }
        }
    }
}

template <uint32_t M_PER_BLOCK, uint32_t N_PER_BLOCK, typename K_ARGS>
struct SharedLayout
{
    static constexpr uint32_t K_TILE = K_ARGS::K_SLICE_COUNT * K_ARGS::K_SLICE_SIZE;
    static constexpr uint32_t A_STRIDE = K_TILE + ASYNC_LOAD_SWIZZLE;
    static constexpr uint32_t B_STRIDE = K_TILE + ASYNC_LOAD_SWIZZLE;
    static constexpr uint32_t A_BYTES = align_up<M_PER_BLOCK * A_STRIDE, SHARED_ALIGNMENT>();
    static constexpr uint32_t B_BYTES = align_up<N_PER_BLOCK * B_STRIDE, SHARED_ALIGNMENT>();
    static constexpr uint32_t A_SCALE_BYTES = align_up<M_PER_BLOCK * sizeof(float), SHARED_ALIGNMENT>();
    static constexpr uint32_t B_SCALE_BYTES = align_up<N_PER_BLOCK * sizeof(float), SHARED_ALIGNMENT>();

    static constexpr uint32_t A0_OFFSET = 0;
    static constexpr uint32_t A1_OFFSET = A_BYTES;
    static constexpr uint32_t B0_OFFSET = 2 * A_BYTES;
    static constexpr uint32_t B1_OFFSET = 2 * A_BYTES + B_BYTES;
    static constexpr uint32_t A_SCALE_OFFSET = 2 * (A_BYTES + B_BYTES);
    static constexpr uint32_t B_SCALE_OFFSET = A_SCALE_OFFSET + A_SCALE_BYTES;
    static constexpr uint32_t ASYNC_BYTES = 2 * (A_BYTES + B_BYTES) + A_SCALE_BYTES + B_SCALE_BYTES;

    static constexpr uint32_t REDUCE_STRIDE = N_PER_BLOCK + REDUCE_SWIZZLE;
    static constexpr uint32_t REDUCE_PLANE = M_PER_BLOCK * REDUCE_STRIDE;
    static constexpr uint32_t REDUCE_BYTES
        = align_up<K_ARGS::K_SLICE_COUNT * REDUCE_PLANE * sizeof(float), SHARED_ALIGNMENT>();
    static constexpr uint32_t TOTAL_BYTES = ASYNC_BYTES > REDUCE_BYTES ? ASYNC_BYTES : REDUCE_BYTES;
};

} // namespace gemm_cuda_detail

template <uint32_t M_PER_BLOCK, uint32_t N_PER_BLOCK, uint32_t M_PER_WARP, uint32_t N_PER_WARP,
    uint32_t GRID_LAYOUT, uint32_t N_BLOCK_SWIZZEL_MASK, typename K_ARGS, typename C_TYPE,
    bool SAFE_INT32_ACCUM>
__global__ __launch_bounds__((M_PER_BLOCK / M_PER_WARP) * (N_PER_BLOCK / N_PER_WARP)
    * K_ARGS::K_SLICE_COUNT * gemm_cuda_detail::WARP_SIZE,
    (M_PER_BLOCK / M_PER_WARP) * (N_PER_BLOCK / N_PER_WARP) * K_ARGS::K_SLICE_COUNT == 16 ? 2 : 1)
void int8_gemm_perchannel_kernel(int8_t const* A_ptr, float const* SFA_ptr, int8_t const* B_ptr,
    float const* SFB_ptr, C_TYPE* C_ptr, uint32_t M, uint32_t N, uint32_t K)
{
    using namespace gemm_cuda_detail;
    constexpr uint32_t K_SPLIT_COUNT = K_ARGS::K_SPLIT_COUNT;
    constexpr uint32_t K_SLICE_COUNT = K_ARGS::K_SLICE_COUNT;
    constexpr uint32_t K_SLICE_SIZE = K_ARGS::K_SLICE_SIZE;
    constexpr uint32_t ASYNC_LOAD_K_SIZE = K_SLICE_COUNT * K_SLICE_SIZE;

    constexpr uint32_t M_WARPS = M_PER_BLOCK / M_PER_WARP;
    constexpr uint32_t N_WARPS = N_PER_BLOCK / N_PER_WARP;
    constexpr uint32_t WARPS_PER_K_SLICE = M_WARPS * N_WARPS;
    constexpr uint32_t WARPS_PER_BLOCK = WARPS_PER_K_SLICE * K_SLICE_COUNT;
    constexpr uint32_t THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr uint32_t THREADS_PER_K_SLICE = WARPS_PER_K_SLICE * WARP_SIZE;

    constexpr uint32_t M_MMA_COUNT = M_PER_WARP / MMA_MN;
    constexpr uint32_t N_MMA_COUNT = N_PER_WARP / MMA_MN;
    constexpr uint32_t C_ELEMS_PER_MMA = 2;
    constexpr bool USE_M16N8K32 = M_PER_WARP % 16 == 0;
    constexpr uint32_t MMA_K_STEP = USE_M16N8K32 ? 32 : MMA_K;
    static_assert(!USE_M16N8K32 || M_MMA_COUNT % 2 == 0);

    constexpr uint32_t A_SIZE_PER_LDG_PER_THREAD = 4;
    constexpr uint32_t A_ASYNC_WARP_COUNT
        = get_async_warp_count<WARPS_PER_BLOCK, ASYNC_LOAD_K_SIZE, A_SIZE_PER_LDG_PER_THREAD>();
    static_assert(A_ASYNC_WARP_COUNT > 0 && A_ASYNC_WARP_COUNT <= WARPS_PER_BLOCK);
    constexpr uint32_t A_SIZE_PER_LDG = A_SIZE_PER_LDG_PER_THREAD * A_ASYNC_WARP_COUNT * WARP_SIZE;
    static_assert(M_PER_BLOCK * ASYNC_LOAD_K_SIZE % A_SIZE_PER_LDG == 0);
    constexpr uint32_t A_LDG_COUNT = M_PER_BLOCK * ASYNC_LOAD_K_SIZE / A_SIZE_PER_LDG;

    constexpr uint32_t B_SIZE_PER_LDG_PER_THREAD = 4;
    constexpr uint32_t B_ASYNC_WARP_COUNT
        = get_async_warp_count<WARPS_PER_BLOCK, ASYNC_LOAD_K_SIZE, B_SIZE_PER_LDG_PER_THREAD>();
    static_assert(B_ASYNC_WARP_COUNT > 0 && B_ASYNC_WARP_COUNT <= WARPS_PER_BLOCK);
    constexpr uint32_t B_SIZE_PER_LDG = B_SIZE_PER_LDG_PER_THREAD * B_ASYNC_WARP_COUNT * WARP_SIZE;
    static_assert(N_PER_BLOCK * ASYNC_LOAD_K_SIZE % B_SIZE_PER_LDG == 0);
    constexpr uint32_t B_LDG_COUNT = N_PER_BLOCK * ASYNC_LOAD_K_SIZE / B_SIZE_PER_LDG;
    static_assert(A_LDG_COUNT > 0 && B_LDG_COUNT > 0);

    static_assert(M_PER_BLOCK % M_PER_WARP == 0 && N_PER_BLOCK % N_PER_WARP == 0);
    static_assert(M_PER_WARP % MMA_MN == 0 && N_PER_WARP % MMA_MN == 0);
    static_assert(K_SLICE_COUNT > 0 && K_SLICE_SIZE > 0 && K_SLICE_SIZE <= 1024);
    static_assert(K_SLICE_SIZE % 128 == 0);
    static_assert(WARPS_PER_BLOCK > 0 && WARPS_PER_BLOCK <= 32);
    static_assert(C_ELEMS_PER_MMA == MMA_MN * MMA_MN / WARP_SIZE);

    using Shared = SharedLayout<M_PER_BLOCK, N_PER_BLOCK, K_ARGS>;
    static_assert(Shared::TOTAL_BYTES <= 227 * 1024);
    extern __shared__ uint4 shared_storage[];
    auto* const shared = reinterpret_cast<int8_t*>(shared_storage);
    auto* const a_scale_smem = reinterpret_cast<float*>(shared + Shared::A_SCALE_OFFSET);
    auto* const b_scale_smem = reinterpret_cast<float*>(shared + Shared::B_SCALE_OFFSET);

    const uint32_t m_block = GRID_LAYOUT ? blockIdx.y : blockIdx.x;
    uint32_t n_block = GRID_LAYOUT ? blockIdx.x : blockIdx.y;
    const uint32_t n_block_count = GRID_LAYOUT ? gridDim.x : gridDim.y;
    if constexpr (N_BLOCK_SWIZZEL_MASK != 0)
    {
        if ((n_block | N_BLOCK_SWIZZEL_MASK) < n_block_count)
            n_block ^= m_block & N_BLOCK_SWIZZEL_MASK;
    }

    const uint32_t m_start = m_block * M_PER_BLOCK;
    const uint32_t n_start = n_block * N_PER_BLOCK;
    const uint32_t warp = threadIdx.x / WARP_SIZE;
    const uint32_t lane = threadIdx.x % WARP_SIZE;
    const uint32_t lane_group = lane / 4;
    const uint32_t lane_in_group = lane % 4;
    const uint32_t m_warp = warp % M_WARPS;
    const uint32_t n_warp = warp % WARPS_PER_K_SLICE / M_WARPS;
    const uint32_t k_slice = warp / WARPS_PER_K_SLICE;
    const uint32_t local_m = m_warp * M_PER_WARP;
    const uint32_t local_n = n_warp * N_PER_WARP;

    const uint32_t logical_split
        = (blockIdx.z + blockIdx.x * gridDim.y + blockIdx.y) % gridDim.z;
    const uint32_t all_k_tiles = K / ASYNC_LOAD_K_SIZE;
    const uint32_t remainder_tiles = all_k_tiles % K_SPLIT_COUNT;
    const uint32_t tiles_per_split = all_k_tiles / K_SPLIT_COUNT + (logical_split < remainder_tiles);
    const uint32_t first_tile = logical_split * (all_k_tiles / K_SPLIT_COUNT)
        + (logical_split < remainder_tiles ? logical_split : remainder_tiles);
    const uint32_t global_k_offset = first_tile * ASYNC_LOAD_K_SIZE;
    const uint32_t K_END = tiles_per_split * ASYNC_LOAD_K_SIZE;
    const bool has_tail = global_k_offset + K_END < K
        && K < global_k_offset + K_END + ASYNC_LOAD_K_SIZE && logical_split == gridDim.z - 1;
    const uint32_t K_OFFSET = K_ARGS::ENABLE_K_DYNAMIC_OFFSET && K_END
        ? (ASYNC_LOAD_K_SIZE * (n_block * 103u + m_block * 137u)) % K_END
        : 0;

    const bool use_cp_async = (K % 4 == 0)
        && (((reinterpret_cast<uintptr_t>(A_ptr) | reinterpret_cast<uintptr_t>(B_ptr)) & 3u) == 0);
    const bool use_cp_async_16 = (K % 16 == 0)
        && (((reinterpret_cast<uintptr_t>(A_ptr) | reinterpret_cast<uintptr_t>(B_ptr)) & 15u) == 0);

    auto prefetch = [&](uint32_t tile, uint32_t buffer)
    {
        uint32_t k_offset = 0;
        if (tile < tiles_per_split)
        {
            k_offset = K_ARGS::ENABLE_K_DYNAMIC_OFFSET && K_END
                ? (tile * ASYNC_LOAD_K_SIZE + K_OFFSET) % K_END
                : tile * ASYNC_LOAD_K_SIZE;
        }
        else
        {
            k_offset = K_END;
        }
        const uint32_t global_k = global_k_offset + k_offset;
        int8_t* const a_smem = shared + (buffer == 0 ? Shared::A0_OFFSET : Shared::A1_OFFSET);
        int8_t* const b_smem = shared + (buffer == 0 ? Shared::B0_OFFSET : Shared::B1_OFFSET);
        // K tile and all full, split, and tail offsets are multiples of 128.
        if (use_cp_async_16)
        {
            load_matrix_tile_16b<M_PER_BLOCK, ASYNC_LOAD_K_SIZE, THREADS_PER_BLOCK>(
                a_smem, A_ptr, m_start, M, global_k, K);
            load_matrix_tile_16b<N_PER_BLOCK, ASYNC_LOAD_K_SIZE, THREADS_PER_BLOCK>(
                b_smem, B_ptr, n_start, N, global_k, K);
        }
        else
        {
            load_matrix_tile<M_PER_BLOCK, ASYNC_LOAD_K_SIZE, A_ASYNC_WARP_COUNT>(
                a_smem, A_ptr, m_start, M, global_k, K, use_cp_async);
            load_matrix_tile<N_PER_BLOCK, ASYNC_LOAD_K_SIZE, B_ASYNC_WARP_COUNT>(
                b_smem, B_ptr, n_start, N, global_k, K, use_cp_async);
        }
        commit_async_loads();
    };

    const uint32_t tile_count = tiles_per_split + static_cast<uint32_t>(has_tail);
    if (tile_count)
        prefetch(0, 0);

    for (uint32_t m = threadIdx.x; m < M_PER_BLOCK; m += THREADS_PER_BLOCK)
        a_scale_smem[m] = m_start + m < M ? SFA_ptr[m_start + m] : 0.0f;
    for (uint32_t n = threadIdx.x; n < N_PER_BLOCK; n += THREADS_PER_BLOCK)
        b_scale_smem[n] = n_start + n < N ? SFB_ptr[n_start + n] : 0.0f;
    wait_async_loads();

    using Accumulator = std::conditional_t<SAFE_INT32_ACCUM, int32_t, float>;
    Accumulator C_acc[M_MMA_COUNT][N_MMA_COUNT][C_ELEMS_PER_MMA] = {};
    uint32_t current_buffer = 0;
    for (uint32_t tile = 0; tile < tile_count; ++tile)
    {
        const uint32_t next_buffer = current_buffer ^ 1u;
        if (tile + 1 < tile_count)
            prefetch(tile + 1, next_buffer);

        int8_t const* const a_smem = shared
            + (current_buffer == 0 ? Shared::A0_OFFSET : Shared::A1_OFFSET);
        int8_t const* const b_smem = shared
            + (current_buffer == 0 ? Shared::B0_OFFSET : Shared::B1_OFFSET);

        for (uint32_t k_base = 0; k_base < K_SLICE_SIZE; k_base += 128)
        {
            int32_t C_partial[M_MMA_COUNT][N_MMA_COUNT][C_ELEMS_PER_MMA] = {};
#pragma unroll
            for (uint32_t step = 0; step < 128; step += MMA_K_STEP)
            {
                const uint32_t k_col = k_slice * K_SLICE_SIZE + k_base + step + lane_in_group * 4;
                if constexpr (USE_M16N8K32)
                {
                    // Each instruction covers two 8-row accumulator tiles and two 16-byte K halves.
                    uint32_t a_frag[M_MMA_COUNT / 2][4];
                    uint32_t b_frag[N_MMA_COUNT][2];
                    const uint32_t k_step = k_slice * K_SLICE_SIZE + k_base + step;
                    const uint32_t a_matrix = lane / 8;
                    const uint32_t a_row_in_matrix = lane % 8;
                    const uint32_t b_lane = lane & 15;
                    const uint32_t b_matrix = b_lane / 8;
                    const uint32_t b_row_in_matrix = b_lane % 8;
#pragma unroll
                    for (uint32_t i = 0; i < M_MMA_COUNT; i += 2)
                    {
                        const uint32_t pair = i / 2;
                        const uint32_t row = local_m + i * MMA_MN + (a_matrix & 1) * MMA_MN + a_row_in_matrix;
                        const uint32_t k_offset = k_step + (a_matrix / 2) * 16;
                        load_ldmatrix_x4(a_frag[pair], a_smem + row * Shared::A_STRIDE + k_offset);
                    }
#pragma unroll
                    for (uint32_t j = 0; j < N_MMA_COUNT; ++j)
                    {
                        const uint32_t row = local_n + j * MMA_MN + b_row_in_matrix;
                        const uint32_t k_offset = k_step + b_matrix * 16;
                        load_ldmatrix_x2(b_frag[j], b_smem + row * Shared::B_STRIDE + k_offset);
                    }
#pragma unroll
                    for (uint32_t i = 0; i < M_MMA_COUNT; i += 2)
                    {
#pragma unroll
                        for (uint32_t j = 0; j < N_MMA_COUNT; ++j)
                        {
                            if constexpr (SAFE_INT32_ACCUM)
                                mma_s8_m16n8k32(C_acc[i][j], C_acc[i + 1][j], a_frag[i / 2][0], a_frag[i / 2][1],
                                    a_frag[i / 2][2], a_frag[i / 2][3], b_frag[j][0], b_frag[j][1]);
                            else
                                mma_s8_m16n8k32(C_partial[i][j], C_partial[i + 1][j], a_frag[i / 2][0], a_frag[i / 2][1],
                                    a_frag[i / 2][2], a_frag[i / 2][3], b_frag[j][0], b_frag[j][1]);
                        }
                    }
                }
                else
                {
                    uint32_t a_frag[M_MMA_COUNT];
                    uint32_t b_frag[N_MMA_COUNT];
#pragma unroll
                    for (uint32_t i = 0; i < M_MMA_COUNT; ++i)
                    {
                        const uint32_t row = local_m + i * MMA_MN + lane_group;
                        const uint32_t offset = row * Shared::A_STRIDE + k_col;
                        a_frag[i] = *reinterpret_cast<uint32_t const*>(a_smem + offset);
                    }
#pragma unroll
                    for (uint32_t j = 0; j < N_MMA_COUNT; ++j)
                    {
                        const uint32_t row = local_n + j * MMA_MN + lane_group;
                        const uint32_t offset = row * Shared::B_STRIDE + k_col;
                        b_frag[j] = *reinterpret_cast<uint32_t const*>(b_smem + offset);
                    }
#pragma unroll
                    for (uint32_t i = 0; i < M_MMA_COUNT; ++i)
                    {
#pragma unroll
                        for (uint32_t j = 0; j < N_MMA_COUNT; ++j)
                        {
                            if constexpr (SAFE_INT32_ACCUM)
                                mma_s8(C_acc[i][j], a_frag[i], b_frag[j]);
                            else
                                mma_s8(C_partial[i][j], a_frag[i], b_frag[j]);
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t i = 0; i < M_MMA_COUNT; ++i)
            {
#pragma unroll
                for (uint32_t j = 0; j < N_MMA_COUNT; ++j)
                {
#pragma unroll
                    for (uint32_t v = 0; v < C_ELEMS_PER_MMA; ++v)
                    {
                        if constexpr (!SAFE_INT32_ACCUM)
                            C_acc[i][j][v] += static_cast<float>(C_partial[i][j][v]);
                    }
                }
            }
        }

        if (tile + 1 < tile_count)
        {
            wait_async_loads();
            current_buffer = next_buffer;
        }
    }

    if constexpr (K_SLICE_COUNT == 1)
    {
        constexpr bool IS_BF16 = std::is_same_v<C_TYPE, __nv_bfloat16>;
        constexpr bool USE_BF16_PAIR = IS_BF16 && N_PER_BLOCK >= 64;
        static_assert(IS_BF16 || std::is_same_v<C_TYPE, float>);

#pragma unroll
        for (uint32_t i = 0; i < M_MMA_COUNT; ++i)
        {
            const uint32_t local_output_m = local_m + lane_group + i * MMA_MN;
            const uint32_t global_m = m_start + local_output_m;
            if (global_m >= M)
                continue;

#pragma unroll
            for (uint32_t j = 0; j < N_MMA_COUNT; ++j)
            {
                const uint32_t local_output_n = local_n + lane_in_group * 2 + j * MMA_MN;
                const uint32_t global_n = n_start + local_output_n;
                if (global_n >= N)
                    continue;

                const float scale_a = a_scale_smem[local_output_m];
                const float scale_b = b_scale_smem[local_output_n];
                const float sum0 = static_cast<float>(C_acc[i][j][0]);
                float scaled0;
                if constexpr (K_SPLIT_COUNT == 1 && N_PER_BLOCK >= 64)
                    scaled0 = (sum0 * scale_a) * scale_b;
                else
                    scaled0 = sum0 * (scale_a * scale_b);

                const size_t output_index = size_t(global_m) * N + global_n;
                const bool has_second = global_n + 1 < N;
                float scaled1 = 0.0f;
                if (has_second)
                {
                    const float scale_b1 = b_scale_smem[local_output_n + 1];
                    const float sum1 = static_cast<float>(C_acc[i][j][1]);
                    if constexpr (K_SPLIT_COUNT == 1 && N_PER_BLOCK >= 64)
                        scaled1 = (sum1 * scale_a) * scale_b1;
                    else
                        scaled1 = sum1 * (scale_a * scale_b1);
                }

                if constexpr (std::is_same_v<C_TYPE, float>)
                {
                    C_ptr[blockIdx.z * size_t(M) * N + output_index] = scaled0;
                    if (has_second)
                        C_ptr[blockIdx.z * size_t(M) * N + output_index + 1] = scaled1;
                }
                else if constexpr (USE_BF16_PAIR)
                {
                    if (has_second)
                    {
                        if ((reinterpret_cast<uintptr_t>(C_ptr + output_index) & 0x3u) == 0)
                        {
                            auto* const packed = reinterpret_cast<__nv_bfloat162*>(C_ptr + output_index);
                            *packed = __floats2bfloat162_rn(scaled0, scaled1);
                        }
                        else
                        {
                            C_ptr[output_index] = __float2bfloat16_rn(scaled0);
                            C_ptr[output_index + 1] = __float2bfloat16_rn(scaled1);
                        }
                    }
                    else
                    {
                        C_ptr[output_index] = __float2bfloat16_rn(scaled0);
                    }
                }
                else
                {
                    C_ptr[output_index] = __float2bfloat16_rn(scaled0);
                    if (has_second)
                        C_ptr[output_index + 1] = __float2bfloat16_rn(scaled1);
                }
            }
        }
        return;
    }

    float* reduce_sm_base = reinterpret_cast<float*>(shared);
    if constexpr (Shared::REDUCE_BYTES <= Shared::A_BYTES + Shared::B_BYTES)
    {
        reduce_sm_base = reinterpret_cast<float*>(shared
            + (current_buffer == 0 ? Shared::A1_OFFSET : Shared::A0_OFFSET));
    }
    __syncthreads();

    const uint32_t local_output_m = local_m + lane_group;
    const uint32_t local_output_n = local_n + lane_in_group * 2;
#pragma unroll
    for (uint32_t i = 0; i < M_MMA_COUNT; ++i)
    {
        const uint32_t m = local_output_m + i * MMA_MN;
#pragma unroll
        for (uint32_t j = 0; j < N_MMA_COUNT; ++j)
        {
            const uint32_t n = local_output_n + j * MMA_MN;
            const size_t index = size_t(k_slice) * Shared::REDUCE_PLANE
                + size_t(m) * Shared::REDUCE_STRIDE + n;
            reduce_sm_base[index] = static_cast<float>(C_acc[i][j][0]);
            reduce_sm_base[index + 1] = static_cast<float>(C_acc[i][j][1]);
        }
    }
    __syncthreads();

    if (k_slice != 0)
        return;

    constexpr bool IS_BF16 = std::is_same_v<C_TYPE, __nv_bfloat16>;
    constexpr bool USE_FLOAT2 = IS_BF16 && N_PER_BLOCK >= 64;
    constexpr uint32_t FLOATS_PER_LDS = USE_FLOAT2 ? 2 : 1;
    static_assert(IS_BF16 || std::is_same_v<C_TYPE, float>);
    static_assert(M_PER_BLOCK * N_PER_BLOCK % THREADS_PER_K_SLICE == 0);
    static_assert((M_PER_BLOCK * N_PER_BLOCK / THREADS_PER_K_SLICE) % FLOATS_PER_LDS == 0);
    constexpr uint32_t LDS_COUNT
        = M_PER_BLOCK * N_PER_BLOCK / THREADS_PER_K_SLICE / FLOATS_PER_LDS;
    constexpr bool ENABLE_ALIGN_LDS
        = THREADS_PER_K_SLICE * FLOATS_PER_LDS % N_PER_BLOCK == 0;

#pragma unroll
    for (uint32_t lds = 0; lds < LDS_COUNT; ++lds)
    {
        uint32_t m_offset = 0;
        uint32_t n_offset = 0;
        if constexpr (ENABLE_ALIGN_LDS)
        {
            m_offset = lds * THREADS_PER_K_SLICE * FLOATS_PER_LDS / N_PER_BLOCK
                + threadIdx.x * FLOATS_PER_LDS / N_PER_BLOCK;
            n_offset = threadIdx.x * FLOATS_PER_LDS % N_PER_BLOCK;
        }
        else
        {
            const uint32_t idx = (lds * THREADS_PER_K_SLICE + threadIdx.x) * FLOATS_PER_LDS;
            m_offset = idx / N_PER_BLOCK;
            n_offset = idx % N_PER_BLOCK;
        }

        const size_t base_index = size_t(m_offset) * Shared::REDUCE_STRIDE + n_offset;
        float sum0;
        float sum1 = 0.0f;
        if constexpr (USE_FLOAT2)
        {
            const float2 pair = *reinterpret_cast<float2 const*>(reduce_sm_base + base_index);
            sum0 = pair.x;
            sum1 = pair.y;
        }
        else
        {
            sum0 = reduce_sm_base[base_index];
        }

        if constexpr (K_SLICE_COUNT > 1)
        {
#pragma unroll
            for (uint32_t s = 1; s < K_SLICE_COUNT; ++s)
            {
                const size_t slice_index = size_t(s) * Shared::REDUCE_PLANE + base_index;
                if constexpr (USE_FLOAT2)
                {
                    const float2 pair = *reinterpret_cast<float2 const*>(reduce_sm_base + slice_index);
                    sum0 += pair.x;
                    sum1 += pair.y;
                }
                else
                {
                    sum0 += reduce_sm_base[slice_index];
                }
            }
        }

        const uint32_t idx = (lds * THREADS_PER_K_SLICE + threadIdx.x) * FLOATS_PER_LDS;
        const uint32_t local_m = idx / N_PER_BLOCK;
        const uint32_t local_n = idx % N_PER_BLOCK;
        const uint32_t global_m = m_start + local_m;
        const uint32_t global_n = n_start + local_n;
        if (global_m >= M || global_n >= N)
            continue;

        const float scale_a = a_scale_smem[local_m];
        const float scale_b = b_scale_smem[local_n];
        float scaled0;
        if constexpr (K_SPLIT_COUNT == 1 && N_PER_BLOCK >= 64)
            scaled0 = (sum0 * scale_a) * scale_b;
        else
            scaled0 = sum0 * (scale_a * scale_b);

        const size_t output_index = size_t(global_m) * N + global_n;
        if constexpr (std::is_same_v<C_TYPE, float>)
        {
            C_ptr[blockIdx.z * size_t(M) * N + output_index] = scaled0;
        }
        else if constexpr (USE_FLOAT2)
        {
            if (global_n + 1 < N)
            {
                const float scale_b1 = b_scale_smem[local_n + 1];
                const float scaled1 = (sum1 * scale_a) * scale_b1;
                auto* const packed = reinterpret_cast<__nv_bfloat162*>(C_ptr + output_index);
                *packed = __floats2bfloat162_rn(scaled0, scaled1);
            }
            else
            {
                C_ptr[output_index] = __float2bfloat16_rn(scaled0);
            }
        }
        else
        {
            C_ptr[output_index] = __float2bfloat16_rn(scaled0);
        }
    }
}

template <uint32_t M_PER_BLOCK, uint32_t N_PER_BLOCK, uint32_t M_PER_WARP, uint32_t N_PER_WARP,
    uint32_t GRID_LAYOUT, uint32_t N_BLOCK_SWIZZEL_MASK, typename K_ARGS>
void int8_gemm_perchannel_quant(void* workspace, void const* A_ptr, void const* SFA_ptr, void const* B_ptr,
    void const* SFB_ptr, void* C_ptr, int M, int N, int K, cudaStream_t stream)
{
    using namespace gemm_cuda_detail;
    constexpr uint32_t K_SPLIT_COUNT = K_ARGS::K_SPLIT_COUNT;
    constexpr uint32_t K_SLICE_COUNT = K_ARGS::K_SLICE_COUNT;
    constexpr uint32_t K_SLICE_SIZE = K_ARGS::K_SLICE_SIZE;
    constexpr uint32_t WARPS_PER_BLOCK
        = (M_PER_BLOCK / M_PER_WARP) * (N_PER_BLOCK / N_PER_WARP) * K_SLICE_COUNT;
    constexpr uint32_t THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    using Output = std::conditional_t<K_SPLIT_COUNT == 1, __nv_bfloat16, float>;
    using Shared = SharedLayout<M_PER_BLOCK, N_PER_BLOCK, K_ARGS>;

    static_assert(M_PER_BLOCK % M_PER_WARP == 0 && N_PER_BLOCK % N_PER_WARP == 0);
    static_assert(M_PER_WARP % MMA_MN == 0 && N_PER_WARP % MMA_MN == 0);
    static_assert(GRID_LAYOUT == 0 || GRID_LAYOUT == 1);
    static_assert(WARPS_PER_BLOCK > 0 && WARPS_PER_BLOCK <= 32);
    static_assert(K_SLICE_COUNT > 0 && K_SLICE_SIZE % 128 == 0 && K_SLICE_SIZE <= 1024);

    if (!A_ptr || !SFA_ptr || !B_ptr || !SFB_ptr || !C_ptr)
        throw std::invalid_argument("GEMM requires A, B, both scale buffers and C");
    if (M <= 0 || N <= 0 || K <= 0)
        throw std::invalid_argument("GEMM dimensions must be positive");

    auto const config = Dispatcher::Config::create<M_PER_BLOCK, N_PER_BLOCK, M_PER_WARP, N_PER_WARP,
        GRID_LAYOUT, N_BLOCK_SWIZZEL_MASK, K_ARGS>();
    std::string reason;
    if (!config.is_ok(M, N, K, &reason))
        throw std::invalid_argument("unsupported GEMM shape/config: " + reason);

    auto* const global_space = static_cast<int8_t*>(workspace);
    if (!global_space && config.total_workspace_bytes(M, N, K) != 0)
        throw std::invalid_argument("GEMM requires workspace");

    void const* kernel_A = A_ptr;
    void const* kernel_B = B_ptr;
    uint32_t kernel_K = K;
    if (!config.is_aligned_k(K) && !config.enable_k_epilogue())
    {
        if (!config.is_support_padding_zero(K, &reason))
            throw std::invalid_argument("padding_zero does not support this K: " + reason);
        const uint32_t padded_K = config.get_aligned_k(K);
        auto* const a_padding
            = global_space + config.a_k_padding_zero_workspace_offset(M, N, K);
        auto* const b_padding
            = global_space + config.b_k_padding_zero_workspace_offset(M, N, K);
        padding_zero(a_padding, static_cast<int8_t const*>(A_ptr), M, padded_K, K, stream);
        padding_zero(b_padding, static_cast<int8_t const*>(B_ptr), N, padded_K, K, stream);
        kernel_A = a_padding;
        kernel_B = b_padding;
        kernel_K = padded_K;
    }

    const uint32_t m_blocks = (uint32_t(M) + M_PER_BLOCK - 1) / M_PER_BLOCK;
    const uint32_t n_blocks = (uint32_t(N) + N_PER_BLOCK - 1) / N_PER_BLOCK;
    const dim3 grid(GRID_LAYOUT ? n_blocks : m_blocks, GRID_LAYOUT ? m_blocks : n_blocks, K_SPLIT_COUNT);

    auto* const ksplit_workspace = global_space
        ? global_space + config.ksplit_workspace_offset(M, N, K)
        : nullptr;
    Output* const output = K_SPLIT_COUNT == 1
        ? static_cast<Output*>(C_ptr)
        : reinterpret_cast<Output*>(ksplit_workspace);

    // Bound the worst-case signed INT8 product magnitude (128 * 128) against INT32_MAX.
    constexpr uint32_t MAX_SAFE_K_FOR_INT32 = 2147483647u / 16384u;
    auto launch_kernel = [&](auto safe_accum_tag)
    {
        constexpr bool SAFE_INT32_ACCUM = decltype(safe_accum_tag)::value;
        if constexpr (Shared::TOTAL_BYTES > 48 * 1024)
        {
            auto const status = cudaFuncSetAttribute(
                int8_gemm_perchannel_kernel<M_PER_BLOCK, N_PER_BLOCK, M_PER_WARP, N_PER_WARP,
                    GRID_LAYOUT, N_BLOCK_SWIZZEL_MASK, K_ARGS, Output, SAFE_INT32_ACCUM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, Shared::TOTAL_BYTES);
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
        }

        int8_gemm_perchannel_kernel<M_PER_BLOCK, N_PER_BLOCK, M_PER_WARP, N_PER_WARP,
            GRID_LAYOUT, N_BLOCK_SWIZZEL_MASK, K_ARGS, Output, SAFE_INT32_ACCUM>
            <<<grid, THREADS_PER_BLOCK, Shared::TOTAL_BYTES, stream>>>(
                static_cast<int8_t const*>(kernel_A), static_cast<float const*>(SFA_ptr),
                static_cast<int8_t const*>(kernel_B), static_cast<float const*>(SFB_ptr), output,
                static_cast<uint32_t>(M), static_cast<uint32_t>(N), kernel_K);
    };
    if (kernel_K <= MAX_SAFE_K_FOR_INT32)
    {
        launch_kernel(std::true_type{});
    }
    else
    {
        launch_kernel(std::false_type{});
    }

    if constexpr (K_SPLIT_COUNT > 1)
    {
        if (cudaPeekAtLastError() != cudaSuccess)
            return;
        auto reduce = Dispatcher::Instance().get_best_reduce(M, N, K_SPLIT_COUNT);
        if (!reduce)
            throw std::runtime_error("no K-split reduction kernel is registered");
        reduce(C_ptr, ksplit_workspace, K_SPLIT_COUNT, size_t(M) * N, stream);
    }
}

} // namespace deepseek_gemm::mygemm

