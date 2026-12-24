#pragma once

#include <cstdint>
#include <stdexcept>

#include <cuda.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/cuda_host_adapter.hpp>

namespace deepseek_gemm::h100_experiment
{

// Cache each tensor separately even when A and B have the same tile shape.
enum class TmaTensor { A, B, C };

template <uint32_t Columns, uint32_t RowsPerTile, TmaTensor Tensor>
CUtensorMap native_tensor_map(void const* pointer, uint64_t rows)
{
    constexpr bool output = Tensor == TmaTensor::C;
    constexpr auto type = output ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_UINT8;
    constexpr uint32_t element_bytes = output ? 2 : 1;
    struct Cache
    {
        void const* pointer = nullptr;
        uint64_t rows = 0;
        CUtensorMap descriptor{};
    };
    static thread_local Cache cache;
    if (cache.pointer != pointer || cache.rows != rows)
    {
        uint64_t const shape[] = {Columns, rows};
        uint64_t const strides[] = {Columns * element_bytes};
        uint32_t const box[] = {128 / element_bytes, RowsPerTile};
        uint32_t const step[] = {1, 1};
        CUtensorMap descriptor{};
        auto status = cutlass::call_cuTensorMapEncodeTiled(&descriptor, type, 2,
            const_cast<void*>(pointer), shape, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (status != CUDA_SUCCESS)
            throw std::runtime_error("SM90 tensor map encoding failed");
        cache = {pointer, rows, descriptor};
    }
    return cache.descriptor;
}

template <uint32_t RowsPerTile, TmaTensor Tensor, uint32_t OutputColumnsPerTile = 64>
CUtensorMap native_tensor_map_runtime(void const* pointer, uint64_t rows, uint32_t columns)
{
    constexpr bool output = Tensor == TmaTensor::C;
    static_assert(!output || OutputColumnsPerTile == 32 || OutputColumnsPerTile == 64);
    constexpr auto type = output ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_UINT8;
    constexpr uint32_t element_bytes = output ? 2 : 1;
    constexpr uint32_t box_columns = output ? OutputColumnsPerTile : 128 / element_bytes;
    constexpr auto swizzle = output && OutputColumnsPerTile == 32
        ? CU_TENSOR_MAP_SWIZZLE_64B
        : CU_TENSOR_MAP_SWIZZLE_128B;
    struct Cache
    {
        void const* pointer = nullptr;
        uint64_t rows = 0;
        uint32_t columns = 0;
        CUtensorMap descriptor{};
    };
    static thread_local Cache cache;
    if (cache.pointer != pointer || cache.rows != rows || cache.columns != columns)
    {
        uint64_t const shape[] = {columns, rows};
        uint64_t const strides[] = {static_cast<uint64_t>(columns) * element_bytes};
        uint32_t const box[] = {box_columns, RowsPerTile};
        uint32_t const step[] = {1, 1};
        CUtensorMap descriptor{};
        auto status = cutlass::call_cuTensorMapEncodeTiled(&descriptor, type, 2,
            const_cast<void*>(pointer), shape, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (status != CUDA_SUCCESS)
            throw std::runtime_error("SM90 runtime tensor map encoding failed");
        cache = {pointer, rows, columns, descriptor};
    }
    return cache.descriptor;
}

template <int TileM, int TileN, int TileK, bool Multicast, bool MulticastA = false>
__device__ __forceinline__ void native_tma_prefetch(CUtensorMap const& a_map, CUtensorMap const& b_map,
    uint64_t& barrier, uint64_t& receiver_barrier, int phase,
    void* shared_a, void* shared_b, int first_m, int first_n, int first_k)
{
    static_assert(TileK % 128 == 0);
    static_assert(!(Multicast && MulticastA));
    constexpr int bytes = (TileM + TileN) * TileK;
    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(&barrier, bytes);
    constexpr uint64_t cache_hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
    auto* const a = static_cast<int8_t*>(shared_a);
    auto* const b = static_cast<int8_t*>(shared_b);
    if constexpr (MulticastA)
    {
        using Barrier = cutlass::arch::ClusterBarrier;
        if (cute::block_rank_in_cluster() == 0)
        {
            Barrier::arrive(&receiver_barrier);
            Barrier::wait(&receiver_barrier, phase);
            for (int k = 0; k < TileK; k += 128)
                cute::SM90_TMA_LOAD_MULTICAST_2D::copy(
                    &a_map, &barrier, 0xff, cache_hint, a + k * TileM, first_k + k, first_m);
        }
        else
        {
            Barrier::arrive(&receiver_barrier, 0, 1);
        }
    }
    else
    {
        for (int k = 0; k < TileK; k += 128)
            cute::SM90_TMA_LOAD_2D::copy(&a_map, &barrier, cache_hint, a + k * TileM, first_k + k, first_m);
    }
    if constexpr (Multicast)
    {
        using Barrier = cutlass::arch::ClusterBarrier;
        if (cute::block_rank_in_cluster() == 0)
        {
            Barrier::arrive(&receiver_barrier);
            Barrier::wait(&receiver_barrier, phase);
            for (int k = 0; k < TileK; k += 128)
                cute::SM90_TMA_LOAD_MULTICAST_2D::copy(
                    &b_map, &barrier, 0x3, cache_hint, b + k * TileN, first_k + k, first_n);
        }
        else
        {
            // Arm this CTA's completion barrier before the first CTA launches the multicast.
            Barrier::arrive(&receiver_barrier, 0, 1);
        }
    }
    else
    {
        for (int k = 0; k < TileK; k += 128)
            cute::SM90_TMA_LOAD_2D::copy(&b_map, &barrier, cache_hint, b + k * TileN, first_k + k, first_n);
    }
}

} // namespace deepseek_gemm::h100_experiment
