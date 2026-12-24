#include <cstdio>
#include <cstdlib>
#include "native_sm90_int8.cuh"

#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/tensor.hpp>

#if defined(MYGEMM_NATIVE_TMA)
#include "native_sm90_tma.cuh"
#endif

#if defined(MYGEMM_NATIVE_PERSISTENT)
#include "native_sm90_persistent.cuh"
#elif defined(MYGEMM_NATIVE_PINGPONG)
#include "native_sm90_pingpong.cuh"
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
#include "native_sm90_pingpong_device.cuh"
#endif
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace deepseek_gemm::h100_experiment
{
namespace
{
namespace cute = ::cute;

constexpr int kTileM = 64;
constexpr int kTileN = 128;
constexpr int kTileK = 128;
constexpr int kStages = 2;
constexpr int kThreads = 128;
constexpr int kN = 4096;
constexpr int kK = 4096;
#if defined(MYGEMM_NATIVE_SINGLE_WG_TILE)
constexpr bool kSingleWgTile = true;
#else
constexpr bool kSingleWgTile = false;
#endif
template <int TileM>
constexpr int tma_consumer_threads()
{
    return kSingleWgTile ? kThreads : (TileM / 64) * kThreads;
}
#if !defined(MYGEMM_NATIVE_TMA)
constexpr int kTilesK = kK / kTileK;
#endif

using SmemLayoutAtom = cute::GMMA::Layout_K_SW128_Atom<int8_t>;
using SmemLayoutA = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileK>{}, cute::Int<kStages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
using SmemLayoutB = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<kTileN>{}, cute::Int<kTileK>{}, cute::Int<kStages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
using MmaAtom = cute::MMA_Atom<cute::SM90_64x128x32_S32S8S8_SS_TN>;
using TiledMma = decltype(cute::make_tiled_mma(MmaAtom{}));

static_assert(cute::cosize_v<SmemLayoutA> == kTileM * kTileK * kStages);
static_assert(cute::cosize_v<SmemLayoutB> == kTileN * kTileK * kStages);

struct SharedStorage
{
    alignas(128) int8_t a[kTileM * kTileK * kStages];
    alignas(128) int8_t b[kTileN * kTileK * kStages];
};

#if defined(MYGEMM_NATIVE_TMA)
template <int Rows, int TileK, int Stages>
using TmaSmemLayout = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<Rows>{}, cute::Int<TileK>{}, cute::Int<Stages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));

template <int TileM, int TileN, int TileK, int Stages, bool SeparateProducer, bool Multicast,
    bool MulticastA = false>
struct TmaSharedStorage
{
    alignas(128) int8_t a[TileM * TileK * Stages];
    alignas(128) int8_t b[TileN * TileK * Stages];
    alignas(8) uint64_t barriers[Stages];
    alignas(8) uint64_t released[SeparateProducer ? Stages : 1];
    alignas(8) uint64_t receivers[(Multicast || MulticastA) ? Stages : 1];
};
#endif

#if !defined(MYGEMM_NATIVE_TMA)
__device__ __forceinline__ void cp_async_16(void* destination, void const* source, bool valid)
{
    uint32_t const shared_address = static_cast<uint32_t>(__cvta_generic_to_shared(destination));
    if (valid)
    {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
            "r"(shared_address), "l"(source) : "memory");
    }
    else
    {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;" ::
            "r"(shared_address), "l"(source) : "memory");
    }
}

__device__ __forceinline__ void commit_async_loads()
{
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void wait_async_loads()
{
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

template <int Rows, class Tensor>
__device__ __forceinline__ void load_tile(Tensor& smem,
    int8_t const* global, int global_row, int row_count, int k_start, int stage)
{
    constexpr int kBytesPerTile = Rows * kTileK;
    constexpr int kChunksPerThread = kBytesPerTile / (kThreads * 16);
    static_assert(kBytesPerTile % (kThreads * 16) == 0);

#pragma unroll
    for (int chunk = 0; chunk < kChunksPerThread; ++chunk)
    {
        int const linear = (threadIdx.x + chunk * kThreads) * 16;
        int const row = linear / kTileK;
        int const col = linear % kTileK;
        int8_t* const destination = &smem(row, col, stage);
        bool const valid = global_row + row < row_count;
        int8_t const* const source = global + size_t(valid ? global_row + row : 0) * kK + k_start + col;
        cp_async_16(destination, source, valid);
    }
}

__global__ void native_sm90_int8_kernel(int M, int8_t const* A, float const* SFA,
    int8_t const* B, float const* SFB, __nv_bfloat16* C)
{
    extern __shared__ __align__(128) unsigned char dynamic_shared[];
    auto& storage = *reinterpret_cast<SharedStorage*>(dynamic_shared);
    auto sA = cute::make_tensor(cute::make_smem_ptr(storage.a), SmemLayoutA{});
    auto sB = cute::make_tensor(cute::make_smem_ptr(storage.b), SmemLayoutB{});

    int const m_start = static_cast<int>(blockIdx.x) * kTileM;
    int const n_start = static_cast<int>(blockIdx.y) * kTileN;
    int const initial_stage = 0;
    load_tile<kTileM>(sA, A, m_start, M, 0, initial_stage);
    load_tile<kTileN>(sB, B, n_start, kN, 0, initial_stage);
    commit_async_loads();
    wait_async_loads();

    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_slice(threadIdx.x);
    auto tCsA = thread_mma.partition_A(sA);
    auto tCsB = thread_mma.partition_B(sB);
    auto tCrA = thread_mma.make_fragment_A(tCsA);
    auto tCrB = thread_mma.make_fragment_B(tCsB);
    auto accum = cute::partition_fragment_C(tiled_mma,
        cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}));

#pragma unroll 1
    for (int tile = 0; tile < kTilesK; ++tile)
    {
        int const current_stage = tile % kStages;
        int const next_stage = current_stage ^ 1;
        if (tile + 1 < kTilesK)
        {
            int const next_k = (tile + 1) * kTileK;
            load_tile<kTileM>(sA, A, m_start, M, next_k, next_stage);
            load_tile<kTileN>(sB, B, n_start, kN, next_k, next_stage);
            commit_async_loads();
        }

        cute::warpgroup_fence_operand(accum);
        cute::warpgroup_arrive();
#pragma unroll
        for (int k_block = 0; k_block < cute::size<2>(tCrA); ++k_block)
        {
            tiled_mma.accumulate_ = tile == 0 && k_block == 0
                ? cute::GMMA::ScaleOut::Zero
                : cute::GMMA::ScaleOut::One;
            cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_block, current_stage),
                tCrB(cute::_, cute::_, k_block, current_stage), accum);
        }
        cute::warpgroup_commit_batch();
        cute::warpgroup_wait<0>();

        if (tile + 1 < kTilesK)
            wait_async_loads();
    }

    auto identity = cute::make_identity_tensor(
        cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}));
    auto thread_identity = thread_mma.partition_C(identity);
    for (int i = 0; i < cute::size(accum); ++i)
    {
        auto const coordinate = thread_identity(i);
        int const local_m = cute::get<0>(coordinate);
        int const local_n = cute::get<1>(coordinate);
        int const global_m = m_start + local_m;
        int const global_n = n_start + local_n;
        if (global_m < M && global_n < kN)
        {
            float value = static_cast<float>(accum(i));
            value = (value * SFA[global_m]) * SFB[global_n];
            C[size_t(global_m) * kN + global_n] = __float2bfloat16_rn(value);
        }
    }
}

#else
template <bool TmaStore>
using OutputMap = std::conditional_t<TmaStore, CUtensorMap, int>;

template <int TileM, int TileN, int Stages, bool PackedStores,
    bool SeparateProducer, bool TmaStore, bool Multicast, int TileK, int MGroup, bool FixedShape = true,
    bool UnifiedScale = false, bool MulticastA = false, bool TransposeOutput = false, bool SplitK = false>
__device__ __forceinline__ void native_sm90_int8_tma_body(int M, int N, int K, float const* SFA, float const* SFB, __nv_bfloat16* C,
    CUtensorMap const& a_map, CUtensorMap const& b_map, OutputMap<TmaStore> const& c_map,
    TmaSharedStorage<TileM, TileN, TileK, Stages, SeparateProducer, Multicast, MulticastA>& storage,
    int32_t* split_output)
{
    static_assert(!(Multicast && MulticastA));
    static_assert(!TransposeOutput || (!FixedShape && !PackedStores && !TmaStore && !UnifiedScale));
    static_assert(!SplitK || (!TmaStore && !Multicast && !MulticastA && !TransposeOutput));
    using LayoutA = TmaSmemLayout<TileM, TileK, Stages>;
    using LayoutB = TmaSmemLayout<TileN, TileK, Stages>;
    static_assert(TileM % 64 == 0);
    static_assert(Stages >= 2);
    if constexpr (FixedShape)
    {
        static_assert(kN % TileN == 0 && kK % TileK == 0);
        static_assert(Stages <= kK / TileK);
    }
    static_assert(cute::cosize_v<LayoutA> == TileM * TileK * Stages);
    static_assert(cute::cosize_v<LayoutB> == TileN * TileK * Stages);
    auto sA = cute::make_tensor(cute::make_smem_ptr(storage.a), LayoutA{});
    auto sB = cute::make_tensor(cute::make_smem_ptr(storage.b), LayoutB{});

    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    int const n = FixedShape ? kN : N;
    int const k = FixedShape ? kK : K;
    int const total_tiles_k = k / TileK;
    int const tiles_k = SplitK ? total_tiles_k / 2 : total_tiles_k;
    int const first_k_tile = SplitK ? static_cast<int>(blockIdx.z) * tiles_k : 0;
    constexpr int ConsumerThreads = tma_consumer_threads<TileM>();
    constexpr int ConsumerWarpgroups = ConsumerThreads / kThreads;
    if (threadIdx.x == 0)
    {
        for (int stage = 0; stage < Stages; ++stage)
        {
            Barrier::init(&storage.barriers[stage], 1);
            if constexpr (SeparateProducer)
                Barrier::init(&storage.released[stage], ConsumerWarpgroups);
            if constexpr (Multicast || MulticastA)
                Barrier::init(&storage.receivers[stage], MulticastA ? 8 : 2);
        }
    }
    cutlass::arch::fence_barrier_init();
    if constexpr (Multicast || MulticastA)
    {
        static_assert(SeparateProducer);
        cute::cluster_sync();
    }
    else
    {
        __syncthreads();
    }

    int m_tile = static_cast<int>(blockIdx.x);
    int n_tile = static_cast<int>(blockIdx.y);
    if constexpr (MGroup > 0)
    {
        static_assert(!Multicast && !MulticastA);
        int const m_tiles = static_cast<int>(gridDim.x);
        int const n_tiles = static_cast<int>(gridDim.y);
        int const linear = n_tile * m_tiles + m_tile;
        int const first_m = linear / (MGroup * n_tiles) * MGroup;
        int const group_size = min(MGroup, m_tiles - first_m);
        int const within_group = linear - first_m * n_tiles;
        m_tile = first_m + within_group % group_size;
        n_tile = within_group / group_size;
    }
    int const m_start = m_tile * TileM;
    int const n_start = n_tile * TileN;
    auto prefetch = [&](int tile)
    {
        int const stage = tile % Stages;
        int const global_tile = first_k_tile + tile;
        native_tma_prefetch<TileM, TileN, TileK, Multicast, MulticastA>(a_map, b_map, storage.barriers[stage],
            storage.receivers[(Multicast || MulticastA) ? stage : 0], (tile / Stages) & 1,
            &sA(0, 0, stage), &sB(0, 0, stage), m_start, n_start, global_tile * TileK);
    };
    if constexpr (SeparateProducer)
    {
        if (threadIdx.x >= ConsumerThreads)
        {
            if (threadIdx.x == ConsumerThreads)
            {
                int stage = 0;
                int phase = 0;
                for (int tile = 0; tile < tiles_k; ++tile)
                {
                    if (tile >= Stages)
                        Barrier::wait(&storage.released[stage], phase ^ 1);
                    int const global_tile = first_k_tile + tile;
                    native_tma_prefetch<TileM, TileN, TileK, Multicast, MulticastA>(a_map, b_map,
                        storage.barriers[stage], storage.receivers[(Multicast || MulticastA) ? stage : 0],
                        phase, &sA(0, 0, stage), &sB(0, 0, stage), m_start, n_start, global_tile * TileK);
                    if (++stage == Stages)
                    {
                        stage = 0;
                        phase ^= 1;
                    }
                }
            }
            return;
        }
    }
    else if (threadIdx.x == 0)
    {
        int const initial_tiles = Stages > 2 ? Stages : 1;
        for (int tile = 0; tile < initial_tiles && tile < tiles_k; ++tile)
            prefetch(tile);
    }
    if constexpr (Stages == 2 && !SeparateProducer)
        Barrier::wait(&storage.barriers[0], 0);

    using Operation = std::conditional_t<TileN == 8, cute::SM90_64x8x32_S32S8S8_SS_TN,
        std::conditional_t<TileN == 16, cute::SM90_64x16x32_S32S8S8_SS_TN,
            std::conditional_t<TileN == 32, cute::SM90_64x32x32_S32S8S8_SS_TN,
                std::conditional_t<TileN == 64, cute::SM90_64x64x32_S32S8S8_SS_TN,
                    std::conditional_t<TileN == 128, cute::SM90_64x128x32_S32S8S8_SS_TN,
                        cute::SM90_64x256x32_S32S8S8_SS_TN>>>>>;
    using WarpgroupLayout = cute::Layout<cute::Shape<cute::Int<ConsumerWarpgroups>, cute::_1, cute::_1>>;
    auto tiled_mma = cute::make_tiled_mma(cute::MMA_Atom<Operation>{}, WarpgroupLayout{});
    auto thread_mma = tiled_mma.get_slice(threadIdx.x);
    auto tCsA = thread_mma.partition_A(sA);
    auto tCsB = thread_mma.partition_B(sB);
    auto tCrA = thread_mma.make_fragment_A(tCsA);
    auto tCrB = thread_mma.make_fragment_B(tCsB);
    auto accum = cute::partition_fragment_C(tiled_mma,
        cute::make_shape(cute::Int<TileM>{}, cute::Int<TileN>{}));

    if constexpr (SeparateProducer)
    {
        if (tiles_k > 0)
        {
            Barrier::wait(&storage.barriers[0], 0);
            cute::warpgroup_fence_operand(accum);
            cute::warpgroup_arrive();
#pragma unroll
            for (int k_block = 0; k_block < cute::size<2>(tCrA); ++k_block)
            {
                tiled_mma.accumulate_ = k_block == 0
                    ? cute::GMMA::ScaleOut::Zero
                    : cute::GMMA::ScaleOut::One;
                cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_block, 0),
                    tCrB(cute::_, cute::_, k_block, 0), accum);
            }
            cute::warpgroup_commit_batch();
        }
        int prev_stage = 0;
        int current_stage = Stages > 1 ? 1 : 0;
        int current_phase = Stages > 1 ? 0 : 1;
        bool const is_wg_leader = (threadIdx.x % kThreads) == 0;
#pragma unroll 1
        for (int tile = 1; tile < tiles_k; ++tile)
        {
            Barrier::wait(&storage.barriers[current_stage], current_phase);
            cute::warpgroup_fence_operand(accum);
            cute::warpgroup_arrive();
#pragma unroll
            for (int k_block = 0; k_block < cute::size<2>(tCrA); ++k_block)
            {
                tiled_mma.accumulate_ = cute::GMMA::ScaleOut::One;
                cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_block, current_stage),
                    tCrB(cute::_, cute::_, k_block, current_stage), accum);
            }
            cute::warpgroup_commit_batch();
            cute::warpgroup_wait<1>();
#if defined(MYGEMM_NATIVE_WGMMA_WAIT_FENCE)
            cute::warpgroup_fence_operand(accum);
#endif
            if (is_wg_leader)
                Barrier::arrive(&storage.released[prev_stage]);
            prev_stage = current_stage;
            if (++current_stage == Stages)
            {
                current_stage = 0;
                current_phase ^= 1;
            }
        }
    }
    else
    {
#pragma unroll 1
        for (int tile = 0; tile < tiles_k; ++tile)
        {
            int const current_stage = tile % Stages;
            int const current_phase = (tile / Stages) & 1;
            if constexpr (Stages > 2)
                Barrier::wait(&storage.barriers[current_stage], current_phase);

            int const next_tile = tile + 1;
            if constexpr (Stages == 2)
            {
                if (next_tile < tiles_k && threadIdx.x == 0)
                    prefetch(next_tile);
            }

            cute::warpgroup_fence_operand(accum);
            cute::warpgroup_arrive();
#pragma unroll
            for (int k_block = 0; k_block < cute::size<2>(tCrA); ++k_block)
            {
                tiled_mma.accumulate_ = tile == 0 && k_block == 0
                    ? cute::GMMA::ScaleOut::Zero
                    : cute::GMMA::ScaleOut::One;
                cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_block, current_stage),
                    tCrB(cute::_, cute::_, k_block, current_stage), accum);
            }
            cute::warpgroup_commit_batch();

            if constexpr (Stages == 2)
            {
                cute::warpgroup_wait<0>();
                if (next_tile < tiles_k)
                {
                    int const next_stage = next_tile % Stages;
                    int const next_phase = (next_tile / Stages) & 1;
                    Barrier::wait(&storage.barriers[next_stage], next_phase);
                }
            }
            else
            {
                if (tile > 0)
                {
                    cute::warpgroup_wait<1>();
#if defined(MYGEMM_NATIVE_WGMMA_WAIT_FENCE)
                    cute::warpgroup_fence_operand(accum);
#endif
                }
                if constexpr (TileM > 64)
                    __syncthreads();
                int const prefetch_tile = tile + Stages - 1;
                if (tile > 0 && prefetch_tile < tiles_k && threadIdx.x == 0)
                    prefetch(prefetch_tile);
            }
        }
    }
    auto identity = cute::make_identity_tensor(
        cute::make_shape(cute::Int<TileM>{}, cute::Int<TileN>{}));
    auto thread_identity = thread_mma.partition_C(identity);
    constexpr bool kPrefetchScaleRegs = TmaStore && PackedStores && !UnifiedScale && !TransposeOutput
        && !SplitK && TileM == 64 && TileN == 64;
    float scale_a_reg[2];
    float2 scale_b_reg[8];
    bool const has_valid_m = !kPrefetchScaleRegs
        || (m_start + cute::get<0>(thread_identity(0)) < M)
        || (m_start + cute::get<0>(thread_identity(2)) < M);
    if constexpr (kPrefetchScaleRegs)
    {
        if (has_valid_m)
        {
#pragma unroll
            for (int r = 0; r < 2; ++r)
            {
                int const gm = m_start + cute::get<0>(thread_identity(r * 2));
                scale_a_reg[r] = gm < M ? __ldg(SFA + gm) : 0.0f;
            }
#pragma unroll
            for (int c = 0; c < 8; ++c)
            {
                int const gn = n_start + cute::get<1>(thread_identity(c * 4));
                scale_b_reg[c] = gn + 1 < n ? __ldg(reinterpret_cast<float2 const*>(SFB + gn)) : make_float2(0.0f, 0.0f);
            }
        }
    }
    if constexpr (Stages > 2 || SeparateProducer)
    {
        cute::warpgroup_wait<0>();
#if defined(MYGEMM_NATIVE_WGMMA_WAIT_FENCE)
        cute::warpgroup_fence_operand(accum);
#endif
    }
    if constexpr (TmaStore)
    {
        static_assert(SeparateProducer && PackedStores && TileN % 64 == 0 && TileN * 2 <= Stages * TileK);
        // The consumers can reuse A's shared storage once both warpgroups have drained.
        cutlass::arch::NamedBarrier::sync(ConsumerThreads, 0);
    }
    if constexpr (UnifiedScale)
    {
        static_assert(SeparateProducer && PackedStores);
        static_assert(TileN <= ConsumerThreads);
        // All WGMMA consumers must stop reading B before its stage storage is reused for scales.
        cutlass::arch::NamedBarrier::sync(ConsumerThreads, 1);
        auto* const scale_b_shared = reinterpret_cast<float*>(storage.b);
        if (threadIdx.x < TileN)
            scale_b_shared[threadIdx.x] = SFB[n_start + threadIdx.x];
        cutlass::arch::NamedBarrier::sync(ConsumerThreads, 1);
    }
    if constexpr (SplitK)
    {
        static_assert(PackedStores && !UnifiedScale);
        size_t const output_elements = static_cast<size_t>(M) * n;
        size_t const split_base = static_cast<size_t>(blockIdx.z) * output_elements;
#pragma unroll
        for (int i = 0; i < cute::size(accum); i += 2)
        {
            auto const coordinate = thread_identity(i);
            int const local_m = cute::get<0>(coordinate);
            int const local_n = cute::get<1>(coordinate);
            int const global_m = m_start + local_m;
            int const global_n = n_start + local_n;
            if (global_m < M && global_n + 1 < n)
            {
                size_t const row_offset = split_base + static_cast<size_t>(global_m) * n;
                split_output[row_offset + global_n] = static_cast<int32_t>(accum(i));
                split_output[row_offset + global_n + 1] = static_cast<int32_t>(accum(i + 1));
            }
        }
    }
    else if (has_valid_m)
    {
#pragma unroll
        for (int i = 0; i < cute::size(accum); i += PackedStores ? 2 : 1)
        {
            auto const coordinate = thread_identity(i);
            int const local_m = cute::get<0>(coordinate);
            int const local_n = cute::get<1>(coordinate);
            int const global_m = TransposeOutput ? n_start + local_n : m_start + local_m;
            int const global_n = TransposeOutput ? m_start + local_m : n_start + local_n;
            if (global_m < M && global_n < n)
            {
                float const scale_a = kPrefetchScaleRegs ? scale_a_reg[(i / 2) & 1] : SFA[global_m];
                auto* output = C + size_t(global_m) * n + global_n;
                if constexpr (TmaStore)
                {
                    // Each 64-column BF16 subtile has a separate SW128 layout.
                    int const byte = local_m * 128 + (local_n % 64) * 2;
                    int const swizzled = byte ^ ((byte >> 3) & 0x70);
                    output = reinterpret_cast<__nv_bfloat16*>(
                        storage.a + local_n / 64 * TileM * 128 + swizzled);
                }
                if constexpr (PackedStores)
                {
                    // The first mode of the GMMA C fragment pairs adjacent N columns.
                    if constexpr (kPrefetchScaleRegs)
                    {
                        float2 const scale_b = scale_b_reg[i / 4];
                        float const value0 = (static_cast<float>(accum(i)) * scale_a) * scale_b.x;
                        float const value1 = (static_cast<float>(accum(i + 1)) * scale_a) * scale_b.y;
                        *reinterpret_cast<__nv_bfloat162*>(output) = __floats2bfloat162_rn(value0, value1);
                    }
                    else if constexpr (UnifiedScale)
                    {
                        float2 const scale_b = *reinterpret_cast<float2 const*>(
                            reinterpret_cast<float const*>(storage.b) + local_n);
                        float const value0 = (static_cast<float>(accum(i)) * scale_a) * scale_b.x;
                        float const value1 = (static_cast<float>(accum(i + 1)) * scale_a) * scale_b.y;
                        *reinterpret_cast<__nv_bfloat162*>(output) = __floats2bfloat162_rn(value0, value1);
                    }
                    else
                    {
                        float2 const scale_b = MGroup > 0 ? *reinterpret_cast<float2 const*>(SFB + global_n)
                                                         : make_float2(SFB[global_n], SFB[global_n + 1]);
                        float const value0 = (static_cast<float>(accum(i)) * scale_a) * scale_b.x;
                        float const value1 = (static_cast<float>(accum(i + 1)) * scale_a) * scale_b.y;
                        *reinterpret_cast<__nv_bfloat162*>(output) = __floats2bfloat162_rn(value0, value1);
                    }
                }
                else
                {
                    *output = __float2bfloat16_rn((static_cast<float>(accum(i)) * scale_a) * SFB[global_n]);
                }
            }
        }
    }

    if constexpr (TmaStore)
    {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        cutlass::arch::NamedBarrier::sync(ConsumerThreads, 0);
        if (threadIdx.x == 0)
        {
            for (int n = 0; n < TileN; n += 64)
                cute::SM90_TMA_STORE_2D::copy(&c_map, storage.a + n / 64 * TileM * 128, n_start + n, m_start);
            cute::tma_store_arrive();
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
    }

    if constexpr (!SeparateProducer)
    {
        __syncthreads();
        if (threadIdx.x == 0)
        {
            for (int stage = 0; stage < Stages; ++stage)
                Barrier::invalidate(&storage.barriers[stage]);
        }
    }
}

template <int TileM, int TileN, int Stages, bool PackedStores,
    bool SeparateProducer, bool TmaStore, bool Multicast, int TileK, int MGroup, bool FixedShape = true,
    bool UnifiedScale = false, bool MulticastA = false, bool TransposeOutput = false, bool SplitK = false>
__global__ void native_sm90_int8_tma_kernel(int M, int N, int K, float const* SFA, float const* SFB, __nv_bfloat16* C,
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const __grid_constant__ OutputMap<TmaStore> c_map, int32_t* split_output)
{
    extern __shared__ __align__(128) unsigned char dynamic_shared[];
    using Shared = TmaSharedStorage<TileM, TileN, TileK, Stages, SeparateProducer, Multicast, MulticastA>;
    auto& storage = *reinterpret_cast<Shared*>(dynamic_shared);
    native_sm90_int8_tma_body<TileM, TileN, Stages, PackedStores, SeparateProducer, TmaStore,
        Multicast, TileK, MGroup, FixedShape, UnifiedScale, MulticastA, TransposeOutput, SplitK>(
            M, N, K, SFA, SFB, C, a_map, b_map, c_map, storage, split_output);
}

__global__ void native_sm90_splitk2_int32_reduce(int M, int N, int32_t const* workspace,
    float const* SFA, float const* SFB, __nv_bfloat16* C)
{
    size_t const index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t const elements = static_cast<size_t>(M) * N;
    if (index < elements)
    {
        int64_t const dot = static_cast<int64_t>(workspace[index])
            + static_cast<int64_t>(workspace[elements + index]);
        int const row = static_cast<int>(index / N);
        int const col = static_cast<int>(index % N);
        float value = static_cast<float>(dot);
        value = (value * SFA[row]) * SFB[col];
        C[index] = __float2bfloat16_rn(value);
    }
}

#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
template <bool Persistent, bool TmaStore>
using FusedOutputMap = std::conditional_t<Persistent, CUtensorMap, OutputMap<TmaStore>>;

template <bool Persistent, int TileM, int TileN, int Stages, bool PackedStores,
    bool SeparateProducer, bool TmaStore, int TileK, int MGroup, bool Raster = false,
    int AScalePolicy = native_sm90_pingpong_detail::kAScaleGlobal,
    int OutputStages = native_sm90_pingpong_detail::kOutputStages, bool FullM = false, int ClusterM = 2>
__global__ __launch_bounds__(Persistent ? native_sm90_pingpong_detail::kThreads
                                        : (kSingleWgTile ? 160 : 384),
    ((Persistent && TileM == 64 && native_sm90_pingpong_detail::kCompactRegs
        && native_sm90_pingpong_detail::kConsumerGroups == 1)
        || (!Persistent && kSingleWgTile)) ? 2 : 1)
void native_sm90_fused_kernel(int M, int N, int K, float const* SFA, float const* SFB, __nv_bfloat16* C,
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const __grid_constant__ FusedOutputMap<Persistent, TmaStore> c_map)
{
    extern __shared__ __align__(1024) unsigned char fused_dynamic_shared[];
    if constexpr (Persistent)
    {
        auto& storage = *reinterpret_cast<native_sm90_pingpong_detail::PingpongStorage<Stages,
            TileM, AScalePolicy, OutputStages, TileK, TileN>*>(fused_dynamic_shared);
        native_sm90_pingpong_detail::native_sm90_pingpong_body<Stages,
            true, false, Raster, TileM, AScalePolicy, OutputStages, TileK, FullM, ClusterM, TileN>(
            M, N, K, SFA, SFB, a_map, b_map, c_map, storage);
    }
    else
    {
        using Shared = TmaSharedStorage<TileM, TileN, TileK, Stages, SeparateProducer, false>;
        auto& storage = *reinterpret_cast<Shared*>(fused_dynamic_shared);
        native_sm90_int8_tma_body<TileM, TileN, Stages, PackedStores, SeparateProducer, TmaStore,
            false, TileK, MGroup, false, true>(M, N, K, SFA, SFB, C, a_map, b_map, c_map, storage, nullptr);
    }
}
#endif
#endif
}

#if defined(MYGEMM_NATIVE_TMA)
namespace
{
template <int TileM, int TileN, int Stages, bool PackedStores, bool SeparateProducer = false,
    bool TmaStore = false, bool Multicast = false, int TileK = kTileK, int MGroup = 0, bool FixedShape = true,
    bool UnifiedScale = false, bool MulticastA = false, bool TransposeOutput = false, bool SplitK = false>
void launch_tma_impl(int m, int n, int k, void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, cudaStream_t stream, int32_t* split_output = nullptr)
{
    static_assert(!SplitK || (!Multicast && !MulticastA));
    if constexpr (SplitK)
    {
        if (!split_output || k <= 0 || k % TileK != 0 || (k / TileK) % 2 != 0
            || n % TileN != 0 || m % TileM != 0 || Stages > (k / TileK) / 2)
            throw std::invalid_argument("invalid Split-K GEMM geometry or workspace");
    }
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));

    constexpr size_t shared_bytes = sizeof(TmaSharedStorage<TileM, TileN, TileK, Stages,
        SeparateProducer, Multicast, MulticastA>);
    auto kernel = native_sm90_int8_tma_kernel<TileM, TileN, Stages, PackedStores, SeparateProducer, TmaStore,
        Multicast, TileK, MGroup, FixedShape, UnifiedScale, MulticastA, TransposeOutput, SplitK>;
    static thread_local int configured_device = -1;
    if (configured_device != device)
    {
        cudaDeviceProp properties{};
        status = cudaGetDeviceProperties(&properties, device);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        if (properties.major != 9 || properties.minor != 0)
            throw std::runtime_error("native TMA INT8 GEMM requires an SM90 GPU");
        if (shared_bytes > static_cast<size_t>(properties.sharedMemPerBlockOptin))
            throw std::runtime_error("native TMA INT8 GEMM exceeds the device shared-memory limit");
        status = cudaFuncSetAttribute(kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared_bytes));
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        configured_device = device;
    }

    OutputMap<TmaStore> c_map{};
    CUtensorMap a_map{};
    CUtensorMap b_map{};
    if constexpr (FixedShape)
    {
        a_map = native_tensor_map<kK, TileM, TmaTensor::A>(a, static_cast<uint64_t>(m));
        b_map = native_tensor_map<kK, TileN, TmaTensor::B>(b, kN);
        if constexpr (TmaStore)
            c_map = native_tensor_map<kN, TileM, TmaTensor::C>(output, static_cast<uint64_t>(m));
    }
    else
    {
        if constexpr (TransposeOutput)
        {
            a_map = native_tensor_map_runtime<TileM, TmaTensor::A>(b, static_cast<uint64_t>(n), k);
            b_map = native_tensor_map_runtime<TileN, TmaTensor::B>(a, static_cast<uint64_t>(m), k);
        }
        else
        {
            a_map = native_tensor_map_runtime<TileM, TmaTensor::A>(a, static_cast<uint64_t>(m), k);
            b_map = native_tensor_map_runtime<TileN, TmaTensor::B>(b, static_cast<uint64_t>(n), k);
        }
        if constexpr (TmaStore)
            c_map = native_tensor_map_runtime<TileM, TmaTensor::C>(output, static_cast<uint64_t>(m), n);
    }
    dim3 const grid(TransposeOutput ? n / TileM : (static_cast<unsigned int>(m) + TileM - 1) / TileM,
        TransposeOutput ? (static_cast<unsigned int>(m) + TileN - 1) / TileN : n / TileN,
        SplitK ? 2 : 1);
    constexpr int threads = tma_consumer_threads<TileM>() + (SeparateProducer ? 32 : 0);
    auto const sfa = static_cast<float const*>(a_scale);
    auto const sfb = static_cast<float const*>(b_scale);
    auto c = static_cast<__nv_bfloat16*>(output);
    if constexpr (Multicast || MulticastA)
    {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        if constexpr (MulticastA)
            attribute.val.clusterDim = {1, 8, 1};
        else
            attribute.val.clusterDim = {2, 1, 1};
        cudaLaunchConfig_t config{grid, dim3(threads), shared_bytes, stream, &attribute, 1};
        status = cudaLaunchKernelEx(&config, kernel, m, n, k, sfa, sfb, c, a_map, b_map, c_map, split_output);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    }
    else
    {
        kernel<<<grid, threads, shared_bytes, stream>>>(m, n, k, sfa, sfb, c, a_map, b_map, c_map, split_output);
    }
}

template <int TileM, int TileN, int Stages, bool PackedStores, bool SeparateProducer = false,
    bool TmaStore = false, bool Multicast = false, int TileK = kTileK, int MGroup = 0>
void launch_tma(int m, void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, cudaStream_t stream)
{
    launch_tma_impl<TileM, TileN, Stages, PackedStores, SeparateProducer, TmaStore,
        Multicast, TileK, MGroup, true>(m, kN, kK, a, a_scale, b, b_scale, output, stream);
}

#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
template <int TileM, int TileN, int Stages, bool TmaStore, int TileK, int MGroup>
void launch_fused_v16(int m, int n, int k, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream)
{
    using Shared = TmaSharedStorage<TileM, TileN, TileK, Stages, true, false>;
    constexpr size_t shared_bytes = sizeof(Shared);
    auto kernel = native_sm90_fused_kernel<false, TileM, TileN, Stages, true, true, TmaStore, TileK, MGroup>;
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    static thread_local int configured_device = -1;
    if (configured_device != device)
    {
        cudaDeviceProp properties{};
        status = cudaGetDeviceProperties(&properties, device);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        if (properties.major != 9 || properties.minor != 0)
            throw std::runtime_error("fused SM90 GEMM requires an SM90 GPU");
        if (shared_bytes > static_cast<size_t>(properties.sharedMemPerBlockOptin))
            throw std::runtime_error("fused V16 GEMM exceeds the device shared-memory limit");
        status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes));
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        configured_device = device;
    }

    CUtensorMap a_map = native_tensor_map_runtime<TileM, TmaTensor::A>(a, static_cast<uint64_t>(m), k);
    CUtensorMap b_map = native_tensor_map_runtime<TileN, TmaTensor::B>(b, static_cast<uint64_t>(n), k);
    OutputMap<TmaStore> c_map{};
    if constexpr (TmaStore)
        c_map = native_tensor_map_runtime<TileM, TmaTensor::C>(output, static_cast<uint64_t>(m), n);
    dim3 const grid((static_cast<unsigned int>(m) + TileM - 1) / TileM, n / TileN);
    constexpr int threads = tma_consumer_threads<TileM>() + 32;
    kernel<<<grid, threads, shared_bytes, stream>>>(m, n, k, static_cast<float const*>(a_scale),
        static_cast<float const*>(b_scale), static_cast<__nv_bfloat16*>(output), a_map, b_map, c_map);
}

template <bool Raster = false, int GridFraction = 4, int Stages = native_sm90_pingpong_detail::kStages,
    int TileM = native_sm90_pingpong_detail::kTileM,
    int AScalePolicy = native_sm90_pingpong_detail::kAScaleGlobal,
    int OutputStages = native_sm90_pingpong_detail::kOutputStages,
    int TileK = native_sm90_pingpong_detail::kTileK, bool FullM = false, int ClusterM = 2,
    int TileN = native_sm90_pingpong_detail::kTileN>
void launch_fused_pingpong_impl(int m, int n, int k, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream)
{
    namespace pp = native_sm90_pingpong_detail;
    static_assert(TileK == 128 || TileK == 256);
    if (m <= 0 || n < TileN || k < TileK || n % TileN != 0 || k % TileK != 0
        || k > std::numeric_limits<int32_t>::max() / (128 * 128)
        || a == nullptr || a_scale == nullptr || b == nullptr || b_scale == nullptr || output == nullptr)
        throw std::invalid_argument("fused pingpong GEMM requires aligned positive N/K and non-null pointers");
    if ((reinterpret_cast<uintptr_t>(a) & 15) != 0 || (reinterpret_cast<uintptr_t>(b) & 15) != 0
        || (reinterpret_cast<uintptr_t>(output) & 15) != 0
        || (reinterpret_cast<uintptr_t>(a_scale) & (alignof(float) - 1)) != 0
        || (reinterpret_cast<uintptr_t>(b_scale) & (alignof(float) - 1)) != 0)
        throw std::invalid_argument("fused pingpong GEMM pointers do not meet tensor-map alignment");

    struct DeviceResources
    {
        int device = -1;
        cudaDeviceProp properties{};
        int active_blocks_per_sm = 0;
        int active_clusters = 0;
    };
    static thread_local DeviceResources resources;
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    if (resources.device != device)
    {
        resources = {};
        resources.device = device;
        status = cudaGetDeviceProperties(&resources.properties, device);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        if (resources.properties.major != 9 || resources.properties.minor != 0)
            throw std::runtime_error("fused pingpong GEMM requires an SM90 GPU");
    }

    constexpr size_t shared_bytes = sizeof(pp::PingpongStorage<Stages, TileM, AScalePolicy, OutputStages, TileK, TileN>);
    auto kernel = native_sm90_fused_kernel<true, TileM, TileN, Stages, true, true, true,
        TileK, 0, Raster, AScalePolicy, OutputStages, FullM, ClusterM>;
    if constexpr (ClusterM == 2)
    {
        if (resources.active_blocks_per_sm == 0)
        {
            if (shared_bytes > static_cast<size_t>(resources.properties.sharedMemPerBlockOptin))
                throw std::runtime_error("fused pingpong GEMM exceeds the device shared-memory limit");
            status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shared_bytes));
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
            status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resources.active_blocks_per_sm, kernel,
                pp::kThreads, shared_bytes);
            if (status != cudaSuccess || resources.active_blocks_per_sm == 0)
                throw std::runtime_error("fused pingpong GEMM cannot reside on the device");
        }
    }
    else
    {
        static_assert(ClusterM == 4 || ClusterM == 8 || ClusterM == 16);
        if (resources.active_clusters == 0)
        {
            if (shared_bytes > static_cast<size_t>(resources.properties.sharedMemPerBlockOptin))
                throw std::runtime_error("fused pingpong GEMM exceeds the device shared-memory limit");
            status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shared_bytes));
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
            if constexpr (ClusterM == 16)
            {
                status = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
                if (status != cudaSuccess)
                    throw std::runtime_error(cudaGetErrorString(status));
            }
            cudaLaunchAttribute occupancy_attribute{};
            occupancy_attribute.id = cudaLaunchAttributeClusterDimension;
            occupancy_attribute.val.clusterDim = {ClusterM, 1, 1};
            cudaLaunchConfig_t occupancy_config{
                dim3(ClusterM), dim3(pp::kThreads), shared_bytes, nullptr, &occupancy_attribute, 1};
            status = cudaOccupancyMaxActiveClusters(&resources.active_clusters,
                reinterpret_cast<void const*>(kernel), &occupancy_config);
            if (status != cudaSuccess || resources.active_clusters == 0)
                throw std::runtime_error("fused pingpong GEMM cluster cannot reside on the device");
        }
    }

    uint64_t const m_tiles = (static_cast<uint64_t>(m) + TileM - 1) / TileM;
    uint64_t const n_tiles = static_cast<uint64_t>(n / TileN);
    uint64_t const total_jobs = (m_tiles / ClusterM) * n_tiles;
    uint64_t const total_pairs = m_tiles * n_tiles / pp::kConsumerGroups;
    if (m_tiles % ClusterM != 0 || total_jobs % pp::kConsumerGroups != 0)
        throw std::invalid_argument("fused pingpong GEMM requires cluster-aligned M tiles and consumer jobs");
    uint64_t const sm_blocks = ClusterM == 2
        ? static_cast<uint64_t>(resources.properties.multiProcessorCount) * resources.active_blocks_per_sm
        : static_cast<uint64_t>(resources.active_clusters) * ClusterM;
    static_assert(GridFraction > 0 && GridFraction <= 4);
    uint64_t const cluster_mask = static_cast<uint64_t>(ClusterM - 1);
    uint64_t const available_blocks = sm_blocks & ~cluster_mask;
    if (available_blocks < static_cast<uint64_t>(ClusterM))
        throw std::runtime_error("fused pingpong GEMM requires a resident CTA cluster");
    uint64_t const scaled_blocks = (available_blocks * GridFraction / 4) & ~cluster_mask;
    uint64_t const desired_blocks = scaled_blocks < static_cast<uint64_t>(ClusterM)
        ? ClusterM : scaled_blocks;
    uint64_t grid_cap = pp::kGridStride ? total_jobs * ClusterM : total_pairs;
    grid_cap &= ~cluster_mask;
    uint64_t const selected_blocks = grid_cap < desired_blocks ? grid_cap : desired_blocks;
    unsigned int const grid_x = static_cast<unsigned int>(selected_blocks & ~cluster_mask);
    if (grid_x == 0 || grid_x > static_cast<unsigned int>(resources.properties.maxGridSize[0]))
        throw std::runtime_error("fused pingpong GEMM grid exceeds the device limit");

    CUtensorMap a_map = native_tensor_map_runtime<TileM, TmaTensor::A>(a, static_cast<uint64_t>(m), k);
    constexpr int b_rows_per_tile = (pp::kUseCutlassPipeline && pp::kFullBMulticast && ClusterM == 2)
            || (pp::kClusterFullBMulticast && ClusterM >= 8)
        ? TileN
        : TileN / ClusterM;
    CUtensorMap b_map = native_tensor_map_runtime<b_rows_per_tile, TmaTensor::B>(
        b, static_cast<uint64_t>(n), k);
#if defined(MYGEMM_NATIVE_PINGPONG_SMALL_EPILOGUE)
    CUtensorMap c_map = native_tensor_map_runtime<64, TmaTensor::C, 32>(
        output, static_cast<uint64_t>(m), n);
#else
    CUtensorMap c_map = native_tensor_map_runtime<TileM, TmaTensor::C>(output, static_cast<uint64_t>(m), n);
#endif
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {ClusterM, 1, 1};
    cudaLaunchConfig_t config{dim3(grid_x), dim3(pp::kThreads), shared_bytes, stream, &attr, 1};
    status = cudaLaunchKernelEx(&config, kernel, m, n, k, static_cast<float const*>(a_scale),
        static_cast<float const*>(b_scale), static_cast<__nv_bfloat16*>(output), a_map, b_map, c_map);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template <bool Raster = false, int GridFraction = 4, int Stages = native_sm90_pingpong_detail::kStages,
    int TileM = native_sm90_pingpong_detail::kTileM,
    int AScalePolicy = native_sm90_pingpong_detail::kAScaleGlobal,
    int OutputStages = native_sm90_pingpong_detail::kOutputStages,
    int TileK = native_sm90_pingpong_detail::kTileK, int ClusterM = 2,
    int TileN = native_sm90_pingpong_detail::kTileN>
void launch_fused_pingpong(int m, int n, int k, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream)
{
#if defined(MYGEMM_NATIVE_PINGPONG_FULL_M_FASTPATH)
    if (m % TileM == 0)
    {
        launch_fused_pingpong_impl<Raster, GridFraction, Stages, TileM, AScalePolicy, OutputStages,
            TileK, true, ClusterM, TileN>(m, n, k, a, a_scale, b, b_scale, output, stream);
        return;
    }
#endif
    launch_fused_pingpong_impl<Raster, GridFraction, Stages, TileM, AScalePolicy, OutputStages,
        TileK, false, ClusterM, TileN>(m, n, k, a, a_scale, b, b_scale, output, stream);
}
#endif
}
#endif

namespace
{
using NativeLaunch = void (*)(int, void const*, void const*, void const*, void const*, void*, cudaStream_t);

struct NativeChoice
{
    char const* config;
    NativeLaunch launch;
};

enum class UnifiedPath { Unsupported, Small32, Small64, Wide, WideCluster2, Main, Large };

UnifiedPath select_unified_path(int m, int n, int k, bool use_cluster2 = false);

struct FusedSelection
{
    bool pingpong;
    UnifiedPath v16_path;
};

FusedSelection select_fused_path(int m, int n, int k)
{
    UnifiedPath const v16 = select_unified_path(m, n, k);
    if (v16 == UnifiedPath::Unsupported)
        return {false, UnifiedPath::Unsupported};
    constexpr int max_k = 0x7fffffff / (128 * 128);
    uint64_t const m_tiles = (static_cast<uint64_t>(m) + 127) / 128;
    uint64_t const n_tiles = static_cast<uint64_t>(n / 128);
    bool const fixed_v16_exception = m == 1024 && n == 4096 && k == 4096;
    bool const pingpong_eligible = m >= 1024 && !fixed_v16_exception
        && n % 128 == 0 && k % 128 == 0 && k <= max_k
        && m_tiles % 2 == 0 && n_tiles % 2 == 0;
    return {pingpong_eligible, v16};
}

UnifiedPath select_unified_path(int m, int n, int k, bool use_cluster2)
{
#if defined(MYGEMM_NATIVE_TMA)
    constexpr int max_k = 0x7fffffff / (128 * 128);
    if (m <= 0 || n <= 0 || n % 256 != 0 || k <= 0 || k > max_k || k % 256 != 0)
        return UnifiedPath::Unsupported;
    int const tile_n = m <= 64 ? 32 : (m <= 128 && n < 5120 ? 64 : 128);
    if (n / tile_n > 65535)
        return UnifiedPath::Unsupported;
    if (m <= 64)
        return UnifiedPath::Small32;
    if (m <= 128)
    {
        if (n < 5120)
            return UnifiedPath::Small64;
        return use_cluster2 && m == 128 ? UnifiedPath::WideCluster2 : UnifiedPath::Wide;
    }
    if (m >= 4096)
        return UnifiedPath::Large;
    return UnifiedPath::Main;
#else
    (void) m;
    (void) n;
    (void) k;
    return UnifiedPath::Unsupported;
#endif
}

#if defined(MYGEMM_NATIVE_TMA) && defined(MYGEMM_NATIVE_PINGPONG_SCALE)
template <int TileM, int TileN, int TileK, int Stages, bool TmaStore, int MGroup, int Persistent,
    int AScalePolicy = native_sm90_pingpong_detail::kAScaleGlobal,
    int OutputStages = native_sm90_pingpong_detail::kOutputStages, int ClusterM = 2>
bool fused_tune_candidate_supports_shape(int m, int n, int k)
{
    static_assert(Persistent >= 0 && Persistent <= 4);
    static_assert(TileK == 128 || TileK == 256);
    static_assert(TileN == 32 || TileN == 64 || TileN == 128 || TileN == 256);
    static_assert(AScalePolicy >= native_sm90_pingpong_detail::kAScaleGlobal
        && AScalePolicy <= native_sm90_pingpong_detail::kAScaleRegister);
    static_assert(Persistent != 0 || AScalePolicy == native_sm90_pingpong_detail::kAScaleGlobal);
    static_assert(OutputStages == 1 || OutputStages == 2);
    static_assert(ClusterM == 2 || ClusterM == 4 || ClusterM == 8 || ClusterM == 16);
    static_assert(ClusterM < 8 || TileN == 128 || (TileN == 256 && TileM == 64));
    constexpr int max_k = std::numeric_limits<int32_t>::max() / (128 * 128);
    if constexpr (TileN == 256)
    {
        if constexpr (!Persistent || TileM != 64 || TileK != 128 || Stages < 4 || Stages > 5
            || !TmaStore || MGroup != 0)
            return false;
        if (m < 1024 || n < 5120)
            return false;
    }
    if constexpr (ClusterM >= 8 && Persistent == 0)
        return false;
    if constexpr (ClusterM == 16 && TileN != 128)
        return false;
    if (m <= 0 || n <= 0 || k <= 0 || n % TileN != 0 || k % TileK != 0 || k > max_k
        || n / TileN > 65535)
        return false;
    if constexpr (TmaStore)
    {
        if (TileN % 64 != 0 || 2 * TileN > Stages * TileK)
            return false;
    }
    uint64_t const m_tiles = (static_cast<uint64_t>(m) + TileM - 1) / TileM;
    uint64_t const n_tiles = static_cast<uint64_t>(n / TileN);
    if constexpr (MGroup > 0)
    {
        if (m_tiles * n_tiles > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
            return false;
    }
    if constexpr (Persistent)
    {
        if constexpr (TileM == 64)
            if (m % TileM != 0)
                return false;
        if constexpr (ClusterM > 2)
        {
            uint64_t const consumer_jobs = (m_tiles / ClusterM) * n_tiles;
            return m_tiles % ClusterM == 0
                && consumer_jobs % native_sm90_pingpong_detail::kConsumerGroups == 0;
        }
        return m_tiles % 2 == 0 && (m_tiles * n_tiles) % 4 == 0;
    }
    return true;
}

template <class Kernel>
bool fused_tune_kernel_resources_fit(Kernel kernel, int threads, size_t dynamic_shared_bytes, int cluster_size)
{
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    if (properties.major != 9 || properties.minor != 0 || threads > properties.maxThreadsPerBlock)
        return false;

    cudaFuncAttributes attributes{};
    status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    if (std::getenv("MYGEMM_RESOURCE_TRACE"))
        std::fprintf(stderr, "kernel-resource threads=%d regs=%d local=%zu shared=%zu static_shared=%zu\n",
            threads, attributes.numRegs, attributes.localSizeBytes, dynamic_shared_bytes, attributes.sharedSizeBytes);
    if (attributes.maxThreadsPerBlock < threads || attributes.localSizeBytes != 0
        || static_cast<uint64_t>(attributes.numRegs) * threads > static_cast<uint64_t>(properties.regsPerBlock)
        || attributes.sharedSizeBytes > static_cast<size_t>(properties.sharedMemPerBlockOptin)
        || dynamic_shared_bytes > static_cast<size_t>(properties.sharedMemPerBlockOptin) - attributes.sharedSizeBytes)
        return false;

    status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(dynamic_shared_bytes));
    if (status == cudaErrorInvalidValue)
    {
        (void) cudaGetLastError();
        return false;
    }
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    if (attributes.maxDynamicSharedSizeBytes < static_cast<int>(dynamic_shared_bytes))
        return false;

    if (cluster_size > 1)
    {
        if (cluster_size == 16)
        {
            status = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            if (status == cudaErrorInvalidValue)
            {
                (void) cudaGetLastError();
                return false;
            }
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
        }
        int active_clusters = 0;
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {static_cast<unsigned int>(cluster_size), 1, 1};
        cudaLaunchConfig_t config{dim3(cluster_size), dim3(threads), dynamic_shared_bytes, nullptr, &attribute, 1};
        status = cudaOccupancyMaxActiveClusters(&active_clusters, reinterpret_cast<void const*>(kernel), &config);
        if (status == cudaErrorInvalidValue || status == cudaErrorInvalidClusterSize)
        {
            (void) cudaGetLastError();
            return false;
        }
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        return active_clusters > 0;
    }

    int active_blocks = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, kernel, threads, dynamic_shared_bytes);
    if (status == cudaErrorInvalidValue)
    {
        (void) cudaGetLastError();
        return false;
    }
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    return active_blocks > 0;
}

template <int TileM, int TileN, int TileK, int Stages, bool TmaStore, int MGroup, int Persistent,
    int AScalePolicy = native_sm90_pingpong_detail::kAScaleGlobal,
    int OutputStages = native_sm90_pingpong_detail::kOutputStages, int ClusterM = 2>
bool fused_tune_candidate_resources_ok()
{
    if constexpr (Persistent)
    {
        namespace pp = native_sm90_pingpong_detail;
        static_assert((TileM == 64 || TileM == pp::kTileM) && (TileN == pp::kTileN || TileN == 256)
            && (TileK == pp::kTileK || TileK == 256));
        static_assert(Stages >= 3 && Stages <= pp::kMaxStages);
        static_assert(TmaStore && MGroup == 0);
        if constexpr (TileN == 256)
            static_assert(TileM == 64 && TileK == 128 && (Stages == 4 || Stages == 5));
        auto kernel = native_sm90_fused_kernel<true, TileM, TileN, Stages, true, true,
            TmaStore, TileK, MGroup, Persistent == 2, AScalePolicy, OutputStages, false, ClusterM>;
        size_t const shared_bytes = sizeof(pp::PingpongStorage<Stages, TileM, AScalePolicy, OutputStages, TileK, TileN>);
        if (!fused_tune_kernel_resources_fit(kernel, pp::kThreads, shared_bytes, ClusterM))
            return false;
#if defined(MYGEMM_NATIVE_PINGPONG_FULL_M_FASTPATH)
        auto full_m_kernel = native_sm90_fused_kernel<true, TileM, TileN, Stages, true, true,
            TmaStore, TileK, MGroup, Persistent == 2, AScalePolicy, OutputStages, true, ClusterM>;
        return fused_tune_kernel_resources_fit(full_m_kernel, pp::kThreads, shared_bytes, ClusterM);
#else
        return true;
#endif
    }
    else
    {
        using Shared = TmaSharedStorage<TileM, TileN, TileK, Stages, true, false>;
        auto kernel = native_sm90_fused_kernel<false, TileM, TileN, Stages, true, true, TmaStore, TileK, MGroup>;
        constexpr int threads = tma_consumer_threads<TileM>() + 32;
        return fused_tune_kernel_resources_fit(kernel, threads, sizeof(Shared), 1);
    }
}

#define MYGEMM_LATEST_SUFFIX_0_0_0 "_direct"
#define MYGEMM_LATEST_SUFFIX_1_0_0 "_tma_store"
#define MYGEMM_LATEST_SUFFIX_1_8_0 "_mgroup8_tma_store"
#define MYGEMM_LATEST_SUFFIX_1_16_0 "_mgroup16_tma_store"
#define MYGEMM_LATEST_SUFFIX_1_0_1 "_cluster2_pingpong"
#define MYGEMM_LATEST_SUFFIX_1_0_2 "_cluster2_pingpong_raster"
#define MYGEMM_LATEST_SUFFIX_1_0_3 "_cluster2_pingpong_grid_half"
#define MYGEMM_LATEST_SUFFIX_1_0_4 "_cluster2_pingpong_grid_three_quarters"
#if defined(MYGEMM_NATIVE_PINGPONG_CLUSTER_FULL_B_MULTICAST)
#define MYGEMM_LATEST_CLUSTER4_SUFFIX_1 "_cluster4_pingpong"
#define MYGEMM_LATEST_CLUSTER4_SUFFIX_2 "_cluster4_pingpong_raster"
#define MYGEMM_LATEST_CLUSTER4_SUFFIX_3 "_cluster4_pingpong_grid_half"
#define MYGEMM_LATEST_CLUSTER4_SUFFIX_4 "_cluster4_pingpong_grid_three_quarters"
#define MYGEMM_LATEST_CLUSTER8_SUFFIX_1 "_cluster8_pingpong_full_b_multicast"
#define MYGEMM_LATEST_CLUSTER8_SUFFIX_2 "_cluster8_pingpong_raster_full_b_multicast"
#define MYGEMM_LATEST_CLUSTER8_SUFFIX_3 "_cluster8_pingpong_grid_half_full_b_multicast"
#define MYGEMM_LATEST_CLUSTER8_SUFFIX_4 "_cluster8_pingpong_grid_three_quarters_full_b_multicast"
#define MYGEMM_LATEST_CLUSTER16_SUFFIX_1 "_cluster16_pingpong_full_b_multicast"
#define MYGEMM_LATEST_CLUSTER16_SUFFIX_2 "_cluster16_pingpong_raster_full_b_multicast"
#define MYGEMM_LATEST_CLUSTER16_SUFFIX_3 "_cluster16_pingpong_grid_half_full_b_multicast"
#define MYGEMM_LATEST_CLUSTER16_SUFFIX_4 "_cluster16_pingpong_grid_three_quarters_full_b_multicast"
#else
#define MYGEMM_LATEST_CLUSTER4_SUFFIX_1 "_cluster4_pingpong"
#define MYGEMM_LATEST_CLUSTER4_SUFFIX_2 "_cluster4_pingpong_raster"
#define MYGEMM_LATEST_CLUSTER4_SUFFIX_3 "_cluster4_pingpong_grid_half"
#define MYGEMM_LATEST_CLUSTER4_SUFFIX_4 "_cluster4_pingpong_grid_three_quarters"
#define MYGEMM_LATEST_CLUSTER8_SUFFIX_1 "_cluster8_pingpong"
#define MYGEMM_LATEST_CLUSTER8_SUFFIX_2 "_cluster8_pingpong_raster"
#define MYGEMM_LATEST_CLUSTER8_SUFFIX_3 "_cluster8_pingpong_grid_half"
#define MYGEMM_LATEST_CLUSTER8_SUFFIX_4 "_cluster8_pingpong_grid_three_quarters"
#define MYGEMM_LATEST_CLUSTER16_SUFFIX_1 "_cluster16_pingpong"
#define MYGEMM_LATEST_CLUSTER16_SUFFIX_2 "_cluster16_pingpong_raster"
#define MYGEMM_LATEST_CLUSTER16_SUFFIX_3 "_cluster16_pingpong_grid_half"
#define MYGEMM_LATEST_CLUSTER16_SUFFIX_4 "_cluster16_pingpong_grid_three_quarters"
#endif
#define MYGEMM_LATEST_CLUSTER_SUFFIX_2(tma, group, persistent) MYGEMM_LATEST_SUFFIX(tma, group, persistent)
#define MYGEMM_LATEST_CLUSTER_SUFFIX_4(tma, group, persistent) MYGEMM_LATEST_CLUSTER4_SUFFIX_##persistent
#define MYGEMM_LATEST_CLUSTER_SUFFIX_8(tma, group, persistent) MYGEMM_LATEST_CLUSTER8_SUFFIX_##persistent
#define MYGEMM_LATEST_CLUSTER_SUFFIX_16(tma, group, persistent) MYGEMM_LATEST_CLUSTER16_SUFFIX_##persistent
#define MYGEMM_LATEST_CLUSTER_SUFFIX_I(cluster, tma, group, persistent) \
    MYGEMM_LATEST_CLUSTER_SUFFIX_##cluster(tma, group, persistent)
#define MYGEMM_LATEST_CLUSTER_SUFFIX(cluster, tma, group, persistent) \
    MYGEMM_LATEST_CLUSTER_SUFFIX_I(cluster, tma, group, persistent)
#define MYGEMM_LATEST_SUFFIX_I(tma, group, persistent) MYGEMM_LATEST_SUFFIX_##tma##_##group##_##persistent
#define MYGEMM_LATEST_SUFFIX(tma, group, persistent) MYGEMM_LATEST_SUFFIX_I(tma, group, persistent)
#define MYGEMM_LATEST_STRING_I(value) #value
#define MYGEMM_LATEST_STRING(value) MYGEMM_LATEST_STRING_I(value)

char const* fused_tune_config_name(int mode, int m, int n, int k)
{
    switch (mode)
    {
#define MYGEMM_LATEST_CANDIDATE(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m) \
    case mode:                                                                                             \
        if (!fused_tune_candidate_supports_shape<tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m>(m, n, k)) \
            return nullptr;                                                                                \
        return "native_sm90_fused_tune_" MYGEMM_LATEST_STRING(tile_m) "x" MYGEMM_LATEST_STRING(tile_n) "x" \
            MYGEMM_LATEST_STRING(tile_k) "_pipeline" MYGEMM_LATEST_STRING(stages)                         \
            MYGEMM_LATEST_CLUSTER_SUFFIX(cluster_m, tma_store, m_group, persistent) "_ascale" MYGEMM_LATEST_STRING(a_scale_policy) \
            "_out" MYGEMM_LATEST_STRING(output_stages);
#if defined(MYGEMM_USE_GENERATED_TUNE_CANDIDATES)
#include <latest_generated_candidates.inc>
#else
#include "legacy_tune_candidates.inc"
#endif
#undef MYGEMM_LATEST_CANDIDATE
    default: return nullptr;
    }
}
#undef MYGEMM_LATEST_STRING
#undef MYGEMM_LATEST_STRING_I
#undef MYGEMM_LATEST_CLUSTER_SUFFIX
#undef MYGEMM_LATEST_CLUSTER_SUFFIX_I
#undef MYGEMM_LATEST_CLUSTER_SUFFIX_4
#undef MYGEMM_LATEST_CLUSTER_SUFFIX_8
#undef MYGEMM_LATEST_CLUSTER_SUFFIX_16
#undef MYGEMM_LATEST_CLUSTER8_SUFFIX_4
#undef MYGEMM_LATEST_CLUSTER8_SUFFIX_3
#undef MYGEMM_LATEST_CLUSTER8_SUFFIX_2
#undef MYGEMM_LATEST_CLUSTER8_SUFFIX_1
#undef MYGEMM_LATEST_CLUSTER16_SUFFIX_4
#undef MYGEMM_LATEST_CLUSTER16_SUFFIX_3
#undef MYGEMM_LATEST_CLUSTER16_SUFFIX_2
#undef MYGEMM_LATEST_CLUSTER16_SUFFIX_1
#undef MYGEMM_LATEST_CLUSTER_SUFFIX_2
#undef MYGEMM_LATEST_CLUSTER4_SUFFIX_4
#undef MYGEMM_LATEST_CLUSTER4_SUFFIX_3
#undef MYGEMM_LATEST_CLUSTER4_SUFFIX_2
#undef MYGEMM_LATEST_CLUSTER4_SUFFIX_1
#undef MYGEMM_LATEST_SUFFIX
#undef MYGEMM_LATEST_SUFFIX_I
#undef MYGEMM_LATEST_SUFFIX_1_0_4
#undef MYGEMM_LATEST_SUFFIX_1_0_3
#undef MYGEMM_LATEST_SUFFIX_1_0_2
#undef MYGEMM_LATEST_SUFFIX_1_0_1
#undef MYGEMM_LATEST_SUFFIX_1_16_0
#undef MYGEMM_LATEST_SUFFIX_1_8_0
#undef MYGEMM_LATEST_SUFFIX_1_0_0
#undef MYGEMM_LATEST_SUFFIX_0_0_0
#endif

char const* unified_config(UnifiedPath path)
{
    switch (path)
    {
    case UnifiedPath::Small32: return "native_sm90_unified_64x32x256_pipeline4_tma_scale_bfirst";
    case UnifiedPath::Small64: return "native_sm90_unified_64x64x256_pipeline4_tma_scale_bfirst";
    case UnifiedPath::Wide: return "native_sm90_unified_64x128x128_pipeline4_tma_store_scale_bfirst";
    case UnifiedPath::WideCluster2:
        return "native_sm90_unified_64x128x128_pipeline4_cluster2_b_multicast_tma_store_scale_bfirst";
    case UnifiedPath::Main: return "native_sm90_unified_128x128x128_pipeline3_tma_store_scale_bfirst";
    case UnifiedPath::Large: return "native_sm90_unified_128x128x128_pipeline6_mgroup16_tma_store_scale_bfirst";
    default: return nullptr;
    }
}

#if !defined(MYGEMM_NATIVE_TMA)
void launch_cpasync(int m, void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, cudaStream_t stream)
{
    dim3 const grid((static_cast<unsigned int>(m) + kTileM - 1) / kTileM, kN / kTileN);
    native_sm90_int8_kernel<<<grid, kThreads, sizeof(SharedStorage), stream>>>(m,
        static_cast<int8_t const*>(a), static_cast<float const*>(a_scale),
        static_cast<int8_t const*>(b), static_cast<float const*>(b_scale), static_cast<__nv_bfloat16*>(output));
}
#endif

NativeChoice select_native(int m)
{
#if defined(MYGEMM_NATIVE_WIDEK) || defined(MYGEMM_NATIVE_ADAPTIVE)
#if defined(MYGEMM_NATIVE_ADAPTIVE)
    if (m <= 8)
        return {};
#endif
    if (m <= 64)
        return {"native_sm90_64x32x256_tma_wgmma_pipeline4_producer",
            launch_tma<64, 32, 4, true, true, false, false, 256>};
    if (m <= 128)
        return {"native_sm90_64x64x256_tma_wgmma_pipeline4_producer",
            launch_tma<64, 64, 4, true, true, false, false, 256>};
#if defined(MYGEMM_NATIVE_PERSISTENT)
    return {"native_sm90_128x128x128_tma_wgmma_persistent3_2wg_tma_store", native_sm90_persistent_run};
#endif
#if defined(MYGEMM_NATIVE_PINGPONG)
#if defined(MYGEMM_NATIVE_PINGPONG_HYBRID)
    if (m >= 4096 && native_sm90_pingpong_uses_cluster(m))
#endif
    {
#if defined(MYGEMM_NATIVE_PINGPONG_CLUSTER)
        if (native_sm90_pingpong_uses_cluster(m))
        {
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
            return {"native_sm90_128x128x128_tma_wgmma_pingpong6_2wg_tma_store2_mc2_async_pipeline_scale_broadcast",
                native_sm90_pingpong_run};
#elif defined(MYGEMM_NATIVE_PINGPONG_RASTER)
            return {"native_sm90_128x128x128_tma_wgmma_pingpong6_2wg_tma_store2_mc2_async_pipeline_cutlass_raster",
                native_sm90_pingpong_run};
#else
            return {"native_sm90_128x128x128_tma_wgmma_pingpong6_2wg_tma_store2_mc2_async_pipeline",
                native_sm90_pingpong_run};
#endif
#elif defined(MYGEMM_NATIVE_PINGPONG_STORE2)
            return {"native_sm90_128x128x128_tma_wgmma_pingpong6_2wg_tma_store2_mc2", native_sm90_pingpong_run};
#else
            return {"native_sm90_128x128x128_tma_wgmma_pingpong6_2wg_tma_store_mc2", native_sm90_pingpong_run};
#endif
        }
#endif
#if defined(MYGEMM_NATIVE_PINGPONG_STORE2)
        return {"native_sm90_128x128x128_tma_wgmma_pingpong6_2wg_tma_store2", native_sm90_pingpong_run};
#else
        return {"native_sm90_128x128x128_tma_wgmma_pingpong6_2wg_tma_store", native_sm90_pingpong_run};
#endif
    }
#endif
#if defined(MYGEMM_NATIVE_TUNED)
    if (m >= 4096)
        return {"native_sm90_128x128x128_tma_wgmma_pipeline3_2wg_tma_store_mgroup16",
            launch_tma<128, 128, 3, true, true, true, false, 128, 16>};
#endif
    return {"native_sm90_128x128x128_tma_wgmma_pipeline3_2wg_tma_store", launch_tma<128, 128, 3, true, true, true>};
#elif defined(MYGEMM_NATIVE_MULTICAST) || defined(MYGEMM_NATIVE_TMA_STORE) || defined(MYGEMM_NATIVE_SPECIALIZED)
    if (m <= 128)
        return {"native_sm90_64x64x128_tma_wgmma_pipeline4_producer", launch_tma<64, 64, 4, true, true>};
#if defined(MYGEMM_NATIVE_MULTICAST)
    if (((static_cast<unsigned int>(m) + 127) / 128) % 2 == 0)
        return {"native_sm90_128x128x128_tma_wgmma_pipeline3_2wg_tma_store_mc2",
            launch_tma<128, 128, 3, true, true, true, true>};
#endif
#if defined(MYGEMM_NATIVE_SPECIALIZED)
    return {"native_sm90_128x128x128_tma_wgmma_pipeline3_2wg_producer", launch_tma<128, 128, 3, true, true>};
#else
    return {"native_sm90_128x128x128_tma_wgmma_pipeline3_2wg_tma_store", launch_tma<128, 128, 3, true, true, true>};
#endif
#elif defined(MYGEMM_NATIVE_COOPERATIVE)
    if (m <= 128)
        return {"native_sm90_64x64x128_tma_wgmma_pipeline4", launch_tma<64, 64, 4, true>};
    return {"native_sm90_128x128x128_tma_wgmma_pipeline3_2wg", launch_tma<128, 128, 3, true>};
#elif defined(MYGEMM_NATIVE_PIPELINE)
    return {"native_sm90_64x128x128_tma_wgmma_pipeline4", launch_tma<64, 128, 4, false>};
#elif defined(MYGEMM_NATIVE_TMA)
    return {"native_sm90_64x128x128_tma_wgmma", launch_tma<64, 128, 2, false>};
#else
    return {"native_sm90_64x128x128_cpasync_wgmma", launch_cpasync};
#endif
}
}

extern "C" int mygemm_smallm_wgmma_cluster8_run(int m, int n, int k,
    void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, void* stream)
{
    if (m < 1 || m > 16 || n != 5120 || k != 6400
        || !a || !a_scale || !b || !b_scale || !output)
        return static_cast<int>(cudaErrorInvalidValue);
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(a_scale)
            | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        return static_cast<int>(cudaErrorInvalidValue);

#if defined(MYGEMM_NATIVE_TMA)
    try
    {
        deepseek_gemm::h100_experiment::launch_tma_impl<64, 64, 4, true, true,
            false, false, 256, 0, false, false, true>(m, n, k, a, a_scale, b, b_scale,
            output, static_cast<cudaStream_t>(stream));
    }
    catch (...)
    {
        return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaGetLastError());
#else
    (void) stream;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

extern "C" int mygemm_wgmma_cluster_n8_m32_run(int m, int n, int k,
    void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, void* stream)
{
    if (m != 32 || !((n == 5120 && k == 6400) || (n == 6144 && k == 4096))
        || !a || !a_scale || !b || !b_scale || !output)
        return static_cast<int>(cudaErrorInvalidValue);
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(a_scale)
            | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        return static_cast<int>(cudaErrorInvalidValue);

#if defined(MYGEMM_NATIVE_TMA)
    try
    {
        deepseek_gemm::h100_experiment::launch_tma_impl<64, 64, 4, true, true,
            false, false, 256, 0, false, false, true>(m, n, k, a, a_scale, b, b_scale,
            output, static_cast<cudaStream_t>(stream));
    }
    catch (...)
    {
        return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaGetLastError());
#else
    (void) stream;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

extern "C" int mygemm_wgmma_splitk2_run(int m, int n, int k, void* workspace,
    void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, void* stream)
{
    // Caller supplies two contiguous MxN INT32 planes: [split, M, N].
    if (!((m == 64 || m == 128) && n == 5120 && k == 12800)
        || !workspace || !a || !a_scale || !b || !b_scale || !output)
        return static_cast<int>(cudaErrorInvalidValue);
    if ((reinterpret_cast<uintptr_t>(workspace) | reinterpret_cast<uintptr_t>(a)
            | reinterpret_cast<uintptr_t>(a_scale) | reinterpret_cast<uintptr_t>(b)
            | reinterpret_cast<uintptr_t>(b_scale) | reinterpret_cast<uintptr_t>(output)) & 15U)
        return static_cast<int>(cudaErrorInvalidValue);

#if defined(MYGEMM_NATIVE_TMA)
    try
    {
        cudaStream_t const cuda_stream = static_cast<cudaStream_t>(stream);
        if (m == 64)
        {
            deepseek_gemm::h100_experiment::launch_tma_impl<64, 64, 6, true, true,
                false, false, 256, 0, false, false, false, false, true>(
                m, n, k, a, a_scale, b, b_scale, output, cuda_stream,
                static_cast<int32_t*>(workspace));
        }
        else
        {
            deepseek_gemm::h100_experiment::launch_tma_impl<64, 128, 4, true, true,
                false, false, 256, 0, false, false, false, false, true>(
                m, n, k, a, a_scale, b, b_scale, output, cuda_stream,
                static_cast<int32_t*>(workspace));
        }
        cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
            return static_cast<int>(status);

        size_t const elements = static_cast<size_t>(m) * n;
        constexpr int threads = 256;
        int const blocks = static_cast<int>((elements + threads - 1) / threads);
        deepseek_gemm::h100_experiment::native_sm90_splitk2_int32_reduce
            <<<blocks, threads, 0, cuda_stream>>>(m, n, static_cast<int32_t const*>(workspace),
                static_cast<float const*>(a_scale), static_cast<float const*>(b_scale),
                static_cast<__nv_bfloat16*>(output));
        return static_cast<int>(cudaGetLastError());
    }
    catch (...)
    {
        return static_cast<int>(cudaErrorUnknown);
    }
#else
    (void) stream;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

extern "C" int mygemm_smallm_wgmma_transpose_run(int m, int n, int k,
    void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, void* stream)
{
    if (m < 1 || m > 16 || n != 5120 || k != 6400
        || !a || !a_scale || !b || !b_scale || !output)
        return static_cast<int>(cudaErrorInvalidValue);
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(a_scale)
            | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        return static_cast<int>(cudaErrorInvalidValue);

#if defined(MYGEMM_NATIVE_TMA)
    try
    {
        deepseek_gemm::h100_experiment::launch_tma_impl<64, 16, 4, false, true,
            false, false, 256, 0, false, false, false, true>(m, n, k, a, a_scale, b, b_scale,
            output, static_cast<cudaStream_t>(stream));
    }
    catch (...)
    {
        return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaGetLastError());
#else
    (void) stream;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

template <int TileN, int TileK, int Stages>
void launch_smallm_wgmma_transpose(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream)
{
    deepseek_gemm::h100_experiment::launch_tma_impl<64, TileN, Stages, false, true,
        false, false, TileK, 0, false, false, false, true>(m, n, k, a, a_scale, b, b_scale, output, stream);
}

extern "C" int mygemm_smallm_wgmma_transpose_mode_run(int mode, int m, int n, int k,
    void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, void* stream)
{
    bool const mode_ok = mode >= 0 && mode < 20;
    int const variant = mode % 10;
    int const tile_n = mode >= 10 ? 8 : 16;
    int const tile_k = variant < 5 ? 128 : 256;
    constexpr int max_k = std::numeric_limits<int32_t>::max() / (128 * 128);
    if (m < 1 || m > (tile_n == 8 ? 16 : 128) || n <= 0 || n % 64 != 0 || k <= 0 || k > max_k
        || k % tile_k != 0 || !mode_ok
        || !a || !a_scale || !b || !b_scale || !output)
        return static_cast<int>(cudaErrorInvalidValue);
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(a_scale)
            | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        return static_cast<int>(cudaErrorInvalidValue);

#if defined(MYGEMM_NATIVE_TMA)
    try
    {
        cudaStream_t const cuda_stream = static_cast<cudaStream_t>(stream);
#define MYGEMM_TRANSPOSE_LAUNCH(mode_id, tile_n, tile_k, stages) \
    case mode_id: launch_smallm_wgmma_transpose<tile_n, tile_k, stages>( \
        m, n, k, a, a_scale, b, b_scale, output, cuda_stream); break
        switch (mode)
        {
        MYGEMM_TRANSPOSE_LAUNCH(0, 16, 128, 2);
        MYGEMM_TRANSPOSE_LAUNCH(1, 16, 128, 3);
        MYGEMM_TRANSPOSE_LAUNCH(2, 16, 128, 4);
        MYGEMM_TRANSPOSE_LAUNCH(3, 16, 128, 5);
        MYGEMM_TRANSPOSE_LAUNCH(4, 16, 128, 6);
        MYGEMM_TRANSPOSE_LAUNCH(5, 16, 256, 2);
        MYGEMM_TRANSPOSE_LAUNCH(6, 16, 256, 3);
        MYGEMM_TRANSPOSE_LAUNCH(7, 16, 256, 4);
        MYGEMM_TRANSPOSE_LAUNCH(8, 16, 256, 5);
        MYGEMM_TRANSPOSE_LAUNCH(9, 16, 256, 6);
        MYGEMM_TRANSPOSE_LAUNCH(10, 8, 128, 2);
        MYGEMM_TRANSPOSE_LAUNCH(11, 8, 128, 3);
        MYGEMM_TRANSPOSE_LAUNCH(12, 8, 128, 4);
        MYGEMM_TRANSPOSE_LAUNCH(13, 8, 128, 5);
        MYGEMM_TRANSPOSE_LAUNCH(14, 8, 128, 6);
        MYGEMM_TRANSPOSE_LAUNCH(15, 8, 256, 2);
        MYGEMM_TRANSPOSE_LAUNCH(16, 8, 256, 3);
        MYGEMM_TRANSPOSE_LAUNCH(17, 8, 256, 4);
        MYGEMM_TRANSPOSE_LAUNCH(18, 8, 256, 5);
        MYGEMM_TRANSPOSE_LAUNCH(19, 8, 256, 6);
        default: return static_cast<int>(cudaErrorInvalidValue);
        }
#undef MYGEMM_TRANSPOSE_LAUNCH
    }
    catch (...)
    {
        return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaGetLastError());
#else
    (void) stream;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

char const* native_sm90_int8_config(int m)
{
    return select_native(m).config;
}

void native_sm90_int8_run(int m, void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, cudaStream_t stream)
{
    if (m <= 0 || !a || !a_scale || !b || !b_scale || !output)
        throw std::invalid_argument("invalid native SM90 INT8 GEMM arguments");
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)
            | reinterpret_cast<uintptr_t>(a_scale) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        throw std::invalid_argument("native SM90 INT8 GEMM pointers require 16-byte alignment");

    auto const choice = select_native(m);
    if (!choice.launch)
        throw std::invalid_argument("M is outside the native SM90 dispatch range");
    choice.launch(m, a, a_scale, b, b_scale, output, stream);
    cudaError_t const status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

bool native_sm90_v16_supports_shape(int m, int n, int k)
{
#if defined(MYGEMM_NATIVE_TMA) && defined(MYGEMM_NATIVE_ADAPTIVE)
    constexpr int max_k = 0x7fffffff / (128 * 128);
    if (m < 9 || n <= 0 || k <= 0 || k > max_k || n % 128 != 0)
        return false;
    int const tile_k = m <= 128 ? 256 : 128;
    int const tile_n = m <= 64 ? 32 : (m <= 128 ? 64 : 128);
    return k % tile_k == 0 && n % tile_n == 0;
#else
    (void) m;
    (void) n;
    (void) k;
    return false;
#endif
}

char const* native_sm90_unified_config(int m, int n, int k)
{
    auto const path = select_unified_path(m, n, k, true);
    return unified_config(path);
}

void native_sm90_unified_run(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream)
{
#if defined(MYGEMM_NATIVE_TMA)
    auto const path = select_unified_path(m, n, k, true);
    if (path == UnifiedPath::Unsupported || !a || !a_scale || !b || !b_scale || !output)
        throw std::invalid_argument("unsupported unified SM90 TMA GEMM arguments");
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)
            | reinterpret_cast<uintptr_t>(a_scale) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        throw std::invalid_argument("unified SM90 TMA GEMM pointers require 16-byte alignment");

    switch (path)
    {
    case UnifiedPath::Small32:
        launch_tma_impl<64, 32, 4, true, true, false, false, 256, 0, false, true>(
            m, n, k, a, a_scale, b, b_scale, output, stream);
        break;
    case UnifiedPath::Small64:
        launch_tma_impl<64, 64, 4, true, true, false, false, 256, 0, false, true>(
            m, n, k, a, a_scale, b, b_scale, output, stream);
        break;
    case UnifiedPath::Wide:
        launch_tma_impl<64, 128, 4, true, true, true, false, 128, 0, false, true>(
            m, n, k, a, a_scale, b, b_scale, output, stream);
        break;
    case UnifiedPath::WideCluster2:
        // M=128 gives exactly two 64-row CTAs; multicast each B tile across that pair.
        launch_tma_impl<64, 128, 4, true, true, true, true, 128, 0, false, true>(
            m, n, k, a, a_scale, b, b_scale, output, stream);
        break;
    case UnifiedPath::Main:
        launch_tma_impl<128, 128, 3, true, true, true, false, 128, 0, false, true>(
            m, n, k, a, a_scale, b, b_scale, output, stream);
        break;
    case UnifiedPath::Large:
        launch_tma_impl<128, 128, 6, true, true, true, false, 128, 16, false, true>(
            m, n, k, a, a_scale, b, b_scale, output, stream);
        break;
    default:
        throw std::invalid_argument("unsupported unified SM90 TMA GEMM shape");
    }
    cudaError_t const status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
#else
    (void) m;
    (void) n;
    (void) k;
    (void) a;
    (void) a_scale;
    (void) b;
    (void) b_scale;
    (void) output;
    (void) stream;
    throw std::runtime_error("unified SM90 TMA GEMM requires a TMA-enabled build");
#endif
}

char const* native_sm90_fused_config(int m, int n, int k)
{
#if defined(MYGEMM_NATIVE_TMA) && defined(MYGEMM_NATIVE_PINGPONG_SCALE)
    auto const selection = select_fused_path(m, n, k);
    if (selection.v16_path == UnifiedPath::Unsupported)
        return nullptr;
    if (selection.pingpong)
        return "native_sm90_fused_pingpong_128x128x128_pipeline6_2wg_cluster2_bmulticast_scale_broadcast";
    switch (selection.v16_path)
    {
    case UnifiedPath::Small32: return "native_sm90_fused_v16_64x32x256_pipeline4_tma_scale_bfirst";
    case UnifiedPath::Small64: return "native_sm90_fused_v16_64x64x256_pipeline4_tma_scale_bfirst";
    case UnifiedPath::Wide: return "native_sm90_fused_v16_64x128x128_pipeline4_tma_store_scale_bfirst";
    case UnifiedPath::Main: return "native_sm90_fused_v16_128x128x128_pipeline3_tma_store_scale_bfirst";
    case UnifiedPath::Large: return "native_sm90_fused_v16_128x128x128_pipeline6_mgroup16_tma_store_scale_bfirst";
    default: return nullptr;
    }
#else
    (void) m;
    (void) n;
    (void) k;
    return nullptr;
#endif
}

char const* native_sm90_fused_tune_config(int mode, int m, int n, int k)
{
#if defined(MYGEMM_NATIVE_TMA) && defined(MYGEMM_NATIVE_PINGPONG_SCALE)
    return fused_tune_config_name(mode, m, n, k);
#else
    (void) mode;
    (void) m;
    (void) n;
    (void) k;
    return nullptr;
#endif
}

bool native_sm90_fused_tune_resources_ok(int mode)
{
#if defined(MYGEMM_NATIVE_TMA) && defined(MYGEMM_NATIVE_PINGPONG_SCALE)
    switch (mode)
    {
#define MYGEMM_LATEST_CANDIDATE(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m) \
    case mode: return fused_tune_candidate_resources_ok<tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m>();
#if defined(MYGEMM_USE_GENERATED_TUNE_CANDIDATES)
#include <latest_generated_candidates.inc>
#else
#include "legacy_tune_candidates.inc"
#endif
#undef MYGEMM_LATEST_CANDIDATE
    default: return false;
    }
#else
    (void) mode;
    return false;
#endif
}

void native_sm90_fused_tune_run(int mode, int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream)
{
#if defined(MYGEMM_NATIVE_TMA) && defined(MYGEMM_NATIVE_PINGPONG_SCALE)
    if (!fused_tune_config_name(mode, m, n, k))
        throw std::invalid_argument("forced fused SM90 tune candidate does not support this shape");
    if (!a || !a_scale || !b || !b_scale || !output)
        throw std::invalid_argument("forced fused SM90 tune candidate received a null pointer");
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)
            | reinterpret_cast<uintptr_t>(a_scale) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        throw std::invalid_argument("fused SM90 TMA GEMM pointers require 16-byte alignment");

#define MYGEMM_LATEST_LAUNCH_0(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m) \
    case mode: launch_fused_v16<tile_m, tile_n, stages, tma_store, tile_k, m_group>(m, n, k, a, a_scale, b, b_scale, output, stream); break;
#define MYGEMM_LATEST_LAUNCH_1(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m) \
    case mode: launch_fused_pingpong<false, 4, stages, tile_m, a_scale_policy, output_stages, tile_k, cluster_m, tile_n>(m, n, k, a, a_scale, b, b_scale, output, stream); break;
#define MYGEMM_LATEST_LAUNCH_2(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m) \
    case mode: launch_fused_pingpong<true, 4, stages, tile_m, a_scale_policy, output_stages, tile_k, cluster_m, tile_n>(m, n, k, a, a_scale, b, b_scale, output, stream); break;
#define MYGEMM_LATEST_LAUNCH_3(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m) \
    case mode: launch_fused_pingpong<false, 2, stages, tile_m, a_scale_policy, output_stages, tile_k, cluster_m, tile_n>(m, n, k, a, a_scale, b, b_scale, output, stream); break;
#define MYGEMM_LATEST_LAUNCH_4(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m) \
    case mode: launch_fused_pingpong<false, 3, stages, tile_m, a_scale_policy, output_stages, tile_k, cluster_m, tile_n>(m, n, k, a, a_scale, b, b_scale, output, stream); break;
#define MYGEMM_LATEST_LAUNCH_SELECT_I(value) MYGEMM_LATEST_LAUNCH_##value
#define MYGEMM_LATEST_LAUNCH_SELECT(value) MYGEMM_LATEST_LAUNCH_SELECT_I(value)
    switch (mode)
    {
#define MYGEMM_LATEST_CANDIDATE(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m) \
    MYGEMM_LATEST_LAUNCH_SELECT(persistent)(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m)
#if defined(MYGEMM_USE_GENERATED_TUNE_CANDIDATES)
#include <latest_generated_candidates.inc>
#else
#include "legacy_tune_candidates.inc"
#endif
#undef MYGEMM_LATEST_CANDIDATE
    default: throw std::invalid_argument("unknown fused SM90 tune candidate");
    }
#undef MYGEMM_LATEST_LAUNCH_SELECT
#undef MYGEMM_LATEST_LAUNCH_SELECT_I
#undef MYGEMM_LATEST_LAUNCH_4
#undef MYGEMM_LATEST_LAUNCH_3
#undef MYGEMM_LATEST_LAUNCH_2
#undef MYGEMM_LATEST_LAUNCH_1
#undef MYGEMM_LATEST_LAUNCH_0
    cudaError_t const status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
#else
    (void) mode;
    (void) m;
    (void) n;
    (void) k;
    (void) a;
    (void) a_scale;
    (void) b;
    (void) b_scale;
    (void) output;
    (void) stream;
    throw std::runtime_error("forced fused SM90 tune candidates require a pingpong_scale build");
#endif
}

void native_sm90_fused_run(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream)
{
#if defined(MYGEMM_NATIVE_TMA) && defined(MYGEMM_NATIVE_PINGPONG_SCALE)
    auto const selection = select_fused_path(m, n, k);
    if (selection.v16_path == UnifiedPath::Unsupported || !a || !a_scale || !b || !b_scale || !output)
        throw std::invalid_argument("unsupported fused SM90 TMA GEMM arguments");
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)
            | reinterpret_cast<uintptr_t>(a_scale) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        throw std::invalid_argument("fused SM90 TMA GEMM pointers require 16-byte alignment");

    if (selection.pingpong)
    {
        launch_fused_pingpong(m, n, k, a, a_scale, b, b_scale, output, stream);
    }
    else
    {
        switch (selection.v16_path)
        {
        case UnifiedPath::Small32:
            launch_fused_v16<64, 32, 4, false, 256, 0>(m, n, k, a, a_scale, b, b_scale, output, stream);
            break;
        case UnifiedPath::Small64:
            launch_fused_v16<64, 64, 4, false, 256, 0>(m, n, k, a, a_scale, b, b_scale, output, stream);
            break;
        case UnifiedPath::Wide:
            launch_fused_v16<64, 128, 4, true, 128, 0>(m, n, k, a, a_scale, b, b_scale, output, stream);
            break;
        case UnifiedPath::Main:
            launch_fused_v16<128, 128, 3, true, 128, 0>(m, n, k, a, a_scale, b, b_scale, output, stream);
            break;
        case UnifiedPath::Large:
            launch_fused_v16<128, 128, 6, true, 128, 16>(m, n, k, a, a_scale, b, b_scale, output, stream);
            break;
        default:
            throw std::invalid_argument("unsupported fused SM90 TMA GEMM shape");
        }
    }
    cudaError_t const status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
#else
    (void) m;
    (void) n;
    (void) k;
    (void) a;
    (void) a_scale;
    (void) b;
    (void) b_scale;
    (void) output;
    (void) stream;
    throw std::runtime_error("fused SM90 TMA GEMM requires a pingpong_scale build");
#endif
}

void native_sm90_v16_run_shape(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream)
{
#if defined(MYGEMM_NATIVE_TMA) && defined(MYGEMM_NATIVE_ADAPTIVE)
    if (!native_sm90_v16_supports_shape(m, n, k) || !a || !a_scale || !b || !b_scale || !output)
        throw std::invalid_argument("unsupported runtime-shape V16 TMA GEMM arguments");
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)
            | reinterpret_cast<uintptr_t>(a_scale) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        throw std::invalid_argument("runtime-shape V16 TMA GEMM pointers require 16-byte alignment");

    if (m <= 64)
        launch_tma_impl<64, 32, 4, true, true, false, false, 256, 0, false>(
            m, n, k, a, a_scale, b, b_scale, output, stream);
    else if (m <= 128)
        launch_tma_impl<64, 64, 4, true, true, false, false, 256, 0, false>(
            m, n, k, a, a_scale, b, b_scale, output, stream);
    else if (m >= 4096)
        launch_tma_impl<128, 128, 3, true, true, true, false, 128, 16, false>(
            m, n, k, a, a_scale, b, b_scale, output, stream);
    else
        launch_tma_impl<128, 128, 3, true, true, true, false, 128, 0, false>(
            m, n, k, a, a_scale, b, b_scale, output, stream);

    cudaError_t const status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
#else
    (void) m;
    (void) n;
    (void) k;
    (void) a;
    (void) a_scale;
    (void) b;
    (void) b_scale;
    (void) output;
    (void) stream;
    throw std::runtime_error("runtime-shape V16 TMA GEMM requires the SM90 adaptive build");
#endif
}

void native_sm90_v16_run_wide(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream)
{
#if defined(MYGEMM_NATIVE_TMA) && defined(MYGEMM_NATIVE_ADAPTIVE)
    constexpr int max_k = 0x7fffffff / (128 * 128);
    if (m < 65 || m > 128 || n <= 0 || n % 128 != 0 || k <= 0 || k > max_k || k % 128 != 0
        || !a || !a_scale || !b || !b_scale || !output)
        throw std::invalid_argument("unsupported wide-tile V16 TMA GEMM arguments");
    if ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)
            | reinterpret_cast<uintptr_t>(a_scale) | reinterpret_cast<uintptr_t>(b_scale)
            | reinterpret_cast<uintptr_t>(output)) & 15U)
        throw std::invalid_argument("wide-tile V16 TMA GEMM pointers require 16-byte alignment");

    launch_tma_impl<64, 128, 4, true, true, true, false, 128, 0, false>(
        m, n, k, a, a_scale, b, b_scale, output, stream);

    cudaError_t const status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
#else
    (void) m;
    (void) n;
    (void) k;
    (void) a;
    (void) a_scale;
    (void) b;
    (void) b_scale;
    (void) output;
    (void) stream;
    throw std::runtime_error("wide-tile V16 TMA GEMM requires the SM90 adaptive build");
#endif
}
}
