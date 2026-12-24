#pragma once

#include "native_sm90_tma.cuh"

#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace deepseek_gemm::h100_experiment::native_sm90_pingpong_detail
{
namespace cute = ::cute;

#if defined(MYGEMM_NATIVE_PINGPONG_RASTER)
constexpr bool kDefaultRaster = true;
#else
constexpr bool kDefaultRaster = false;
#endif

constexpr int kTileM = 128;
constexpr int kTileN = 128;
constexpr int kTileK = 128;
constexpr int kStages = 6;
constexpr int kProducerThreads = 128;
constexpr int kConsumerThreads = 128;
constexpr int kThreads = kProducerThreads + 2 * kConsumerThreads;
constexpr int kNHalf = 64;
constexpr int kEpilogueBarrierBase = 1;
constexpr int kAScaleGlobal = 0;
constexpr int kAScaleShared = 1;
constexpr int kAScaleRegister = 2;
#if defined(MYGEMM_NATIVE_PINGPONG_STORE2)
constexpr int kOutputStages = 2;
#else
constexpr int kOutputStages = 1;
#endif

using SmemLayoutAtom = cute::GMMA::Layout_K_SW128_Atom<int8_t>;
template <int Stages, int TileM = kTileM>
using SmemLayoutA = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<TileM>{}, cute::Int<kTileK>{}, cute::Int<Stages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
template <int Stages>
using SmemLayoutB = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<kTileN>{}, cute::Int<kTileK>{}, cute::Int<Stages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
using MmaAtom = cute::MMA_Atom<cute::SM90_64x128x32_S32S8S8_SS_TN>;
using WarpgroupLayout = cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>;
using TiledMma = decltype(cute::make_tiled_mma(MmaAtom{}, WarpgroupLayout{}));
using MathOrderBarrier = cutlass::OrderedSequenceBarrier<2, 2>;
using Barrier = cutlass::arch::ClusterTransactionBarrier;
template <int Stages>
using TmaPipeline = cutlass::PipelineTmaAsync<Stages>;

#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
constexpr bool kUseCutlassPipeline = true;
#else
constexpr bool kUseCutlassPipeline = false;
#endif

static_assert(cute::size(TiledMma{}) == kConsumerThreads);

template <int TileM, int Policy>
struct AScaleCacheStorage
{};

template <int TileM>
struct AScaleCacheStorage<TileM, kAScaleShared>
{
    alignas(16) float values[2][TileM];
};

template <int Stages, int TileM = kTileM, int AScalePolicy = kAScaleGlobal, int OutputStages = kOutputStages>
struct alignas(128) PingpongStorage
{
    static_assert(Stages >= 3 && Stages <= kStages);
    static_assert(TileM == 64 || TileM == kTileM);
    static_assert(AScalePolicy >= kAScaleGlobal && AScalePolicy <= kAScaleRegister);
    static_assert(OutputStages == 1 || OutputStages == 2);
    static_assert(cute::cosize_v<SmemLayoutA<Stages, TileM>> == TileM * kTileK * Stages);
    static_assert(cute::cosize_v<SmemLayoutB<Stages>> == kTileN * kTileK * Stages);
    struct alignas(8) ManualPipelineStorage
    {
        uint64_t loaded[Stages];
        uint64_t released[Stages];
    };
    union alignas(16) MainloopPipelineStorage
    {
        ManualPipelineStorage manual;
        typename TmaPipeline<Stages>::SharedStorage cutlass;
    };

    alignas(128) int8_t a[TileM * kTileK * Stages];
    alignas(128) int8_t b[kTileN * kTileK * Stages];
    alignas(128) uint8_t output[OutputStages][TileM * kNHalf * sizeof(__nv_bfloat16)];
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
    alignas(16) float b_scale[kTileN];
#endif
    AScaleCacheStorage<TileM, AScalePolicy> a_scale_cache;
    MainloopPipelineStorage mainloop;
    alignas(8) uint64_t multicast_ready[Stages];
    alignas(16) MathOrderBarrier::SharedStorage math_order;
};
static_assert(offsetof(PingpongStorage<kStages>, output) % 1024 == 0);
using PingpongStorage64 = PingpongStorage<kStages, 64>;
static_assert(offsetof(PingpongStorage64, output) % 1024 == 0);

__device__ __forceinline__ int swizzle_128_byte_offset(int local_m, int local_n)
{
    int const byte = local_m * 128 + (local_n % kNHalf) * sizeof(__nv_bfloat16);
    return byte ^ ((byte >> 3) & 0x70);
}

template <bool Clustered, bool Raster = kDefaultRaster, int TileM = kTileM>
__device__ __forceinline__ void job_coordinates(uint64_t job, int m_tiles, int n_tiles,
    int rank, int& m_start, int& n_start)
{
    constexpr int cluster_m = Clustered ? 2 : 1;
    int const m_groups = m_tiles / cluster_m;
    if constexpr (Raster && Clustered)
    {
        if (n_tiles <= m_tiles)
        {
            m_start = (static_cast<int>(job / n_tiles) * cluster_m + rank) * TileM;
            n_start = static_cast<int>(job % n_tiles) * kTileN;
            return;
        }
    }
    if (job <= 0xffffffffULL)
    {
        uint32_t const index = static_cast<uint32_t>(job);
        uint32_t const groups = static_cast<uint32_t>(m_groups);
        m_start = (static_cast<int>(index % groups) * cluster_m + rank) * TileM;
        n_start = static_cast<int>(index / groups) * kTileN;
    }
    else
    {
        m_start = (static_cast<int>(job % m_groups) * cluster_m + rank) * TileM;
        n_start = static_cast<int>(job / m_groups) * kTileN;
    }
}

template <bool Raster = kDefaultRaster>
__device__ __forceinline__ uint64_t pingpong_job(uint64_t pair, uint64_t pair_stride,
    uint64_t cluster_slot, int wg, uint64_t total_pairs)
{
    if constexpr (Raster)
    {
        uint64_t const wave_start = pair - cluster_slot;
        if (total_pairs - wave_start >= pair_stride)
            return 2 * wave_start + cluster_slot + static_cast<uint64_t>(wg) * pair_stride;
    }
    return pair * 2 + wg;
}

template <int Stages, bool Clustered, int TileM, class Storage, class TensorA, class TensorB>
__device__ __forceinline__ void prefetch_tile(CUtensorMap const& a_map, CUtensorMap const& b_map,
    Storage& storage, TensorA& sA, TensorB& sB, uint64_t sequence, int k_start,
    int m_start, int n_start, int rank)
{
    int const stage = static_cast<int>(sequence % Stages);
    int const phase = static_cast<int>((sequence / Stages) & 1);
    if constexpr (Clustered)
    {
        auto& loaded = storage.mainloop.manual.loaded[stage];
        auto& ready = storage.multicast_ready[stage];
        constexpr uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
        Barrier::arrive_and_expect_tx(&loaded, (TileM + kTileN) * kTileK);
        cute::SM90_TMA_LOAD_2D::copy(&a_map, &loaded, hint, &sA(0, 0, stage), k_start, m_start);

        // Arm both destinations before either CTA multicasts its 64-column portion of B.
        Barrier::arrive(&ready);
        Barrier::arrive(&ready, static_cast<uint32_t>(rank ^ 1), 1);
        Barrier::wait(&ready, phase);
        int const n_offset = rank * (kTileN / 2);
        cute::SM90_TMA_LOAD_MULTICAST_2D::copy(
            &b_map, &loaded, 0x3, hint, &sB(n_offset, 0, stage), k_start, n_start + n_offset);
    }
    else
    {
        native_tma_prefetch<TileM, kTileN, kTileK, false>(a_map, b_map,
            storage.mainloop.manual.loaded[stage], storage.mainloop.manual.released[stage], phase,
            &sA(0, 0, stage), &sB(0, 0, stage), m_start, n_start, k_start);
    }
}

template <int Stages, class TensorA, class TensorB>
__device__ __forceinline__ void prefetch_tile_cutlass(CUtensorMap const& a_map, CUtensorMap const& b_map,
    TmaPipeline<Stages>& pipeline, typename TmaPipeline<Stages>::PipelineState& producer_state,
    TensorA& sA, TensorB& sB, uint64_t sequence, int k_start,
    int m_start, int n_start, int rank)
{
    pipeline.producer_acquire(producer_state);
    auto* const barrier = reinterpret_cast<uint64_t*>(pipeline.producer_get_barrier(producer_state));
    int const stage = static_cast<int>(producer_state.index());
    constexpr uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
    cute::SM90_TMA_LOAD_2D::copy(&a_map, barrier, hint,
        &sA(0, 0, stage), k_start, m_start);
    int const n_offset = rank * (kTileN / 2);
    cute::SM90_TMA_LOAD_MULTICAST_2D::copy(&b_map, barrier, 0x3, hint,
        &sB(n_offset, 0, stage), k_start, n_start + n_offset);
    ++producer_state;
}

template <int Stages, bool Clustered, bool FixedShape, bool Raster = kDefaultRaster,
    int TileM = kTileM, int AScalePolicy = kAScaleGlobal, int OutputStages = kOutputStages>
__device__ __forceinline__ void native_sm90_pingpong_body(int M, int N, int K,
    float const* SFA, float const* SFB, CUtensorMap const& a_map,
    CUtensorMap const& b_map, CUtensorMap const& c_map,
    PingpongStorage<Stages, TileM, AScalePolicy, OutputStages>& storage)
{
    static_assert(AScalePolicy == kAScaleGlobal || Clustered);
    using Pipeline = TmaPipeline<Stages>;
    auto sA = cute::make_tensor(cute::make_smem_ptr(storage.a), SmemLayoutA<Stages, TileM>{});
    auto sB = cute::make_tensor(cute::make_smem_ptr(storage.b), SmemLayoutB<Stages>{});

    constexpr int cluster_m = Clustered ? 2 : 1;
    int const role = threadIdx.x < kProducerThreads ? -1
        : static_cast<int>((threadIdx.x - kProducerThreads) / kConsumerThreads);
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
    typename Pipeline::Params pipeline_params;
    pipeline_params.role = role < 0 ? Pipeline::ThreadCategory::Producer
                                    : Pipeline::ThreadCategory::Consumer;
    pipeline_params.is_leader = threadIdx.x == 0;
    pipeline_params.num_consumers = kConsumerThreads;
    pipeline_params.num_producers = 1;
    pipeline_params.transaction_bytes = (TileM + kTileN) * kTileK;
    using ClusterShape = cute::Shape<cute::Int<cluster_m>, cute::_1, cute::_1>;
    using InitPipeline = cute::conditional_t<Clustered, cute::true_type, cute::false_type>;
    Pipeline mainloop_pipeline(storage.mainloop.cutlass, pipeline_params, ClusterShape{},
        InitPipeline{}, InitPipeline{});
#endif
    typename MathOrderBarrier::Params order_params;
    order_params.group_id = role < 0 ? 0 : static_cast<uint32_t>(role);
    order_params.group_size = kConsumerThreads;
    MathOrderBarrier math_order(storage.math_order, order_params);

    int const m_tiles = static_cast<int>((static_cast<uint64_t>(M) + TileM - 1) / TileM);
    int const n_tiles = FixedShape ? 4096 / kTileN : N / kTileN;
    int const k_tiles = FixedShape ? 4096 / kTileK : K / kTileK;
    int const rank = Clustered ? static_cast<int>(cute::block_rank_in_cluster()) : 0;
    uint64_t const first_pair = blockIdx.x / cluster_m;
    uint64_t const pair_stride = gridDim.x / cluster_m;
    uint64_t const total_jobs = static_cast<uint64_t>(m_tiles / cluster_m) * n_tiles;
    uint64_t const total_pairs = total_jobs / 2;

    if (threadIdx.x == 0)
    {
        if constexpr (!(Clustered && kUseCutlassPipeline))
        {
            for (int stage = 0; stage < Stages; ++stage)
            {
                Barrier::init(&storage.mainloop.manual.loaded[stage], 1);
                Barrier::init(&storage.mainloop.manual.released[stage], 1);
                if constexpr (Clustered)
                    Barrier::init(&storage.multicast_ready[stage], 2);
            }
            cutlass::arch::fence_barrier_init();
        }
    }
    if constexpr (Clustered)
        cute::cluster_sync();
    else
        __syncthreads();

    if (role < 0)
    {
        cutlass::arch::warpgroup_reg_dealloc<40>();
        if (threadIdx.x == 0)
        {
            uint64_t sequence = 0;
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
            auto producer_state = cutlass::make_producer_start_state<Pipeline>();
#endif
            for (uint64_t pair = first_pair; pair < total_pairs; pair += pair_stride)
            {
                for (int wg = 0; wg < 2; ++wg)
                {
                    int m_start = 0;
                    int n_start = 0;
                    auto const job = Clustered
                        ? pingpong_job<Raster>(pair, pair_stride, first_pair, wg, total_pairs)
                        : pair * 2 + wg;
                    job_coordinates<Clustered, Raster, TileM>(job, m_tiles, n_tiles, rank, m_start, n_start);
                    for (int tile = 0; tile < k_tiles; ++tile, ++sequence)
                    {
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
                        if constexpr (Clustered)
                        {
                            prefetch_tile_cutlass<Stages>(a_map, b_map, mainloop_pipeline, producer_state,
                                sA, sB, sequence, tile * kTileK, m_start, n_start, rank);
                        }
                        else
#endif
                        {
                            if (sequence >= Stages)
                            {
                                int const stage = static_cast<int>(sequence % Stages);
                                int const phase = static_cast<int>(((sequence / Stages) - 1) & 1);
                                Barrier::wait(&storage.mainloop.manual.released[stage], phase);
                            }
                            prefetch_tile<Stages, Clustered, TileM>(a_map, b_map, storage, sA, sB, sequence,
                                tile * kTileK, m_start, n_start, rank);
                        }
                    }
                }
            }
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
            if constexpr (Clustered)
                mainloop_pipeline.producer_tail(producer_state);
#endif
        }
        return;
    }

    cutlass::arch::warpgroup_reg_alloc<232>();
    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_slice((threadIdx.x - kProducerThreads) % kConsumerThreads);
    auto tCsA = thread_mma.partition_A(sA);
    auto tCsB = thread_mma.partition_B(sB);
    auto tCrA = thread_mma.make_fragment_A(tCsA);
    auto tCrB = thread_mma.make_fragment_B(tCsB);
    auto accum = cute::partition_fragment_C(tiled_mma,
        cute::make_shape(cute::Int<TileM>{}, cute::Int<kTileN>{}));
    auto identity = cute::make_identity_tensor(
        cute::make_shape(cute::Int<TileM>{}, cute::Int<kTileN>{}));
    auto thread_identity = thread_mma.partition_C(identity);

    int const wg = role;
    int const epilogue_barrier = kEpilogueBarrierBase + wg;
    uint64_t pair_iteration = 0;
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
    auto consumer_read_state = typename Pipeline::PipelineState{};
    consumer_read_state.advance(wg * k_tiles);
    auto consumer_release_state = consumer_read_state;
#endif
    for (uint64_t pair = first_pair; pair < total_pairs; pair += pair_stride)
    {
        auto const job = Clustered
            ? pingpong_job<Raster>(pair, pair_stride, first_pair, wg, total_pairs)
            : pair * 2 + wg;
        int m_start = 0;
        int n_start = 0;
        job_coordinates<Clustered, Raster, TileM>(job, m_tiles, n_tiles, rank, m_start, n_start);

        math_order.wait();
        for (int tile = 0; tile < k_tiles; ++tile)
        {
            uint64_t const sequence = pair_iteration * (2 * k_tiles) + wg * k_tiles + tile;
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
            int const stage = Clustered
                ? __shfl_sync(0xffffffff, consumer_read_state.index(), 0)
                : static_cast<int>(sequence % Stages);
#else
            int const stage = static_cast<int>(sequence % Stages);
#endif
            int const phase = static_cast<int>((sequence / Stages) & 1);
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
            if constexpr (Clustered)
                mainloop_pipeline.consumer_wait(consumer_read_state);
            else
#endif
            Barrier::wait(&storage.mainloop.manual.loaded[stage], phase);

            cute::warpgroup_fence_operand(accum);
            cute::warpgroup_arrive();
#pragma unroll
            for (int k_block = 0; k_block < cute::size<2>(tCrA); ++k_block)
            {
                tiled_mma.accumulate_ = tile == 0 && k_block == 0
                    ? cute::GMMA::ScaleOut::Zero
                    : cute::GMMA::ScaleOut::One;
                cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_block, stage),
                    tCrB(cute::_, cute::_, k_block, stage), accum);
            }
            cute::warpgroup_commit_batch();

            if (tile > 0)
            {
                cute::warpgroup_wait<1>();
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
                if constexpr (Clustered)
                    mainloop_pipeline.consumer_release(consumer_release_state);
                else
#endif
                if ((threadIdx.x - kProducerThreads) % kConsumerThreads == 0)
                    Barrier::arrive(&storage.mainloop.manual.released[(sequence - 1) % Stages]);
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
                if constexpr (Clustered)
                    ++consumer_release_state;
                ++consumer_read_state;
#endif
            }
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
            else if constexpr (Clustered)
                ++consumer_read_state;
#endif
        }

        math_order.arrive();
        cute::warpgroup_wait<0>();
        uint64_t const last_sequence = pair_iteration * (2 * k_tiles) + wg * k_tiles + k_tiles - 1;
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
        if constexpr (Clustered)
            mainloop_pipeline.consumer_release(consumer_release_state);
        else
#endif
        if ((threadIdx.x - kProducerThreads) % kConsumerThreads == 0)
            Barrier::arrive(&storage.mainloop.manual.released[last_sequence % Stages]);
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
        if constexpr (Clustered)
        {
            ++consumer_release_state;
            consumer_read_state.advance(k_tiles);
            consumer_release_state.advance(k_tiles);
        }
#endif

        math_order.wait();
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
        if constexpr (Clustered)
        {
            int const scale_leader = kProducerThreads + wg * kConsumerThreads;
            int const scale_lane = threadIdx.x - scale_leader;
            if constexpr (AScalePolicy == kAScaleShared)
            {
                if (scale_lane < TileM)
                {
                    int const global_m = m_start + scale_lane;
                    storage.a_scale_cache.values[wg][scale_lane] = global_m < M ? SFA[global_m] : 0.0f;
                }
            }
            if (scale_lane < kTileN)
                storage.b_scale[scale_lane] = SFB[n_start + scale_lane];
            cutlass::arch::NamedBarrier::sync(kConsumerThreads, epilogue_barrier);
        }
#endif
        float a_scale_cache[TileM / 64][16];
        if constexpr (AScalePolicy == kAScaleRegister)
        {
#pragma unroll
            for (int m_fragment = 0; m_fragment < TileM / 64; ++m_fragment)
            {
#pragma unroll
                for (int i = 0; i < 32; i += 2)
                {
                    auto const coordinate = thread_identity(m_fragment * 64 + i);
                    int const global_m = m_start + cute::get<0>(coordinate);
                    a_scale_cache[m_fragment][i / 2] = global_m < M ? SFA[global_m] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int n_half = 0; n_half < 2; ++n_half)
        {
            auto* const shared_output = storage.output[n_half % OutputStages];
#pragma unroll
            for (int m_fragment = 0; m_fragment < TileM / 64; ++m_fragment)
            {
#pragma unroll
                for (int i = 0; i < 32; i += 2)
                {
                    int const index = m_fragment * 64 + n_half * 32 + i;
                    auto const coordinate = thread_identity(index);
                    int const local_m = cute::get<0>(coordinate);
                    int const local_n = cute::get<1>(coordinate);
                    int const global_m = m_start + local_m;
                    int const global_n = n_start + local_n;
                    if (global_m < M)
                    {
                        float scale_a;
                        if constexpr (AScalePolicy == kAScaleShared)
                            scale_a = storage.a_scale_cache.values[wg][local_m];
                        else if constexpr (AScalePolicy == kAScaleRegister)
                            scale_a = a_scale_cache[m_fragment][i / 2];
                        else
                            scale_a = SFA[global_m];
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
                        float2 scale_b;
                        float value0;
                        float value1;
                        if constexpr (Clustered)
                        {
                            scale_b = make_float2(storage.b_scale[local_n], storage.b_scale[local_n + 1]);
                            value0 = (static_cast<float>(accum(index)) * scale_a) * scale_b.x;
                            value1 = (static_cast<float>(accum(index + 1)) * scale_a) * scale_b.y;
                        }
                        else
                        {
                            scale_b = make_float2(SFB[global_n], SFB[global_n + 1]);
                            value0 = (static_cast<float>(accum(index)) * scale_a) * scale_b.x;
                            value1 = (static_cast<float>(accum(index + 1)) * scale_a) * scale_b.y;
                        }
#else
                        float2 const scale_b = make_float2(SFB[global_n], SFB[global_n + 1]);
                        float const value0 = (static_cast<float>(accum(index)) * scale_a) * scale_b.x;
                        float const value1 = (static_cast<float>(accum(index + 1)) * scale_a) * scale_b.y;
#endif
                        auto* destination = reinterpret_cast<__nv_bfloat162*>(shared_output
                            + swizzle_128_byte_offset(local_m, local_n));
                        *destination = __floats2bfloat162_rn(value0, value1);
                    }
                }
            }

            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            cutlass::arch::NamedBarrier::sync(kConsumerThreads, epilogue_barrier);
            int const leader = kProducerThreads + wg * kConsumerThreads;
            if (threadIdx.x == leader)
            {
                cute::SM90_TMA_STORE_2D::copy(&c_map, shared_output,
                    n_start + n_half * kNHalf, m_start);
                cute::tma_store_arrive();
                if (OutputStages == 1 || n_half == 1)
                    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
            // Separate shared stages let the first output store run during the second half's conversion.
            if (OutputStages == 1 || n_half == 1)
                cutlass::arch::NamedBarrier::sync(kConsumerThreads, epilogue_barrier);
        }
        math_order.arrive();
        ++pair_iteration;
    }

    int const leader = kProducerThreads + wg * kConsumerThreads;
    if (threadIdx.x == leader)
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    cutlass::arch::NamedBarrier::sync(kConsumerThreads, epilogue_barrier);
}


} // namespace deepseek_gemm::h100_experiment::native_sm90_pingpong_detail
