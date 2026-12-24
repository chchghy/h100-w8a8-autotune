#pragma once

#include "native_sm90_tma.cuh"

#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/arch/copy_sm90.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/bfloat16.h>
#include <cutlass/half.h>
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
constexpr int kMaxStages = 9;
constexpr int kProducerThreads = 128;
constexpr int kConsumerThreads = 128;
#if defined(MYGEMM_NATIVE_PINGPONG_CONSUMER_GROUPS)
constexpr int kConsumerGroups = MYGEMM_NATIVE_PINGPONG_CONSUMER_GROUPS;
#else
constexpr int kConsumerGroups = 2;
#endif
static_assert(kConsumerGroups == 1 || kConsumerGroups == 2);
constexpr int kThreads = kProducerThreads + kConsumerGroups * kConsumerThreads;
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
template <int Stages, int TileM = kTileM, int TileK = kTileK>
using SmemLayoutA = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<TileM>{}, cute::Int<TileK>{}, cute::Int<Stages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
template <int Stages, int TileK = kTileK, int TileN = kTileN>
using SmemLayoutB = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<TileN>{}, cute::Int<TileK>{}, cute::Int<Stages>{}),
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

#if defined(MYGEMM_NATIVE_PINGPONG_FULL_B_MULTICAST)
constexpr bool kFullBMulticast = true;
#else
constexpr bool kFullBMulticast = false;
#endif

#if defined(MYGEMM_NATIVE_PINGPONG_CLUSTER_FULL_B_MULTICAST)
constexpr bool kClusterFullBMulticast = true;
#else
constexpr bool kClusterFullBMulticast = false;
#endif

#if defined(MYGEMM_NATIVE_PINGPONG_COMPACT_REGS)
constexpr bool kCompactRegs = true;
#else
constexpr bool kCompactRegs = false;
#endif

#if defined(MYGEMM_NATIVE_PINGPONG_GRID_STRIDE)
constexpr bool kGridStride = true;
#else
constexpr bool kGridStride = false;
#endif

#if defined(MYGEMM_NATIVE_PINGPONG_SMALL_EPILOGUE)
constexpr bool kSmallEpilogue = true;
#else
constexpr bool kSmallEpilogue = false;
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

template <int Stages, int TileM = kTileM, int AScalePolicy = kAScaleGlobal,
    int OutputStages = kOutputStages, int TileK = kTileK, int TileN = kTileN>
struct alignas(128) PingpongStorage
{
    static_assert(Stages >= 3 && Stages <= kMaxStages);
    static_assert(TileM == 64 || TileM == kTileM);
    static_assert(TileK == 128 || TileK == 256);
    static_assert(TileN == 128 || TileN == 256);
    static_assert(AScalePolicy >= kAScaleGlobal && AScalePolicy <= kAScaleRegister);
    static_assert(OutputStages == 1 || OutputStages == 2);
    static_assert(cute::cosize_v<SmemLayoutA<Stages, TileM, TileK>> == TileM * TileK * Stages);
    static_assert(cute::cosize_v<SmemLayoutB<Stages, TileK, TileN>> == TileN * TileK * Stages);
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

    alignas(128) int8_t a[TileM * TileK * Stages];
    alignas(128) int8_t b[TileN * TileK * Stages];
    alignas(128) uint8_t output[OutputStages][kSmallEpilogue
        ? 64 * 32 * sizeof(__nv_bfloat16)
        : TileM * kNHalf * sizeof(__nv_bfloat16)];
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE) && !defined(MYGEMM_NATIVE_PINGPONG_SCALE_REGS)
    alignas(16) float b_scale[TileN];
#endif
#if !defined(MYGEMM_NATIVE_PINGPONG_SCALE_REGS)
    AScaleCacheStorage<TileM, AScalePolicy> a_scale_cache;
#endif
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

template <bool Clustered, bool Raster = kDefaultRaster, int TileM = kTileM, int ClusterM = 2,
    int TileN = kTileN>
__device__ __forceinline__ void job_coordinates(uint64_t job, int m_tiles, int n_tiles,
    int rank, int& m_start, int& n_start)
{
    constexpr int cluster_m = Clustered ? ClusterM : 1;
    int const m_groups = m_tiles / cluster_m;
    if constexpr (Raster && Clustered)
    {
        if (m_tiles >= 64 && n_tiles >= 100)
        {
            constexpr int kSwizzleG = 8;
            uint32_t const idx = static_cast<uint32_t>(job);
            uint32_t const strip_jobs = static_cast<uint32_t>(m_groups * kSwizzleG);
            uint32_t const strip = idx / strip_jobs;
            uint32_t const rem = idx - strip * strip_jobs;
            int const n_base = static_cast<int>(strip) * kSwizzleG;
            int const strip_w = (n_tiles - n_base) < kSwizzleG ? (n_tiles - n_base) : kSwizzleG;
            int const mg = static_cast<int>(rem / static_cast<uint32_t>(strip_w));
            int const nt = n_base + static_cast<int>(rem % static_cast<uint32_t>(strip_w));
            m_start = (mg * cluster_m + rank) * TileM;
            n_start = nt * TileN;
            return;
        }
        if (n_tiles <= m_tiles)
        {
            m_start = (static_cast<int>(job / n_tiles) * cluster_m + rank) * TileM;
            n_start = static_cast<int>(job % n_tiles) * TileN;
            return;
        }
    }
    if (job <= 0xffffffffULL)
    {
        uint32_t const index = static_cast<uint32_t>(job);
        uint32_t const groups = static_cast<uint32_t>(m_groups);
        m_start = (static_cast<int>(index % groups) * cluster_m + rank) * TileM;
        n_start = static_cast<int>(index / groups) * TileN;
    }
    else
    {
        m_start = (static_cast<int>(job % m_groups) * cluster_m + rank) * TileM;
        n_start = static_cast<int>(job / m_groups) * TileN;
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

template <int Stages, int TileK, bool Clustered, int TileM, int ClusterM, int TileN,
    class Storage, class TensorA, class TensorB>
__device__ __forceinline__ void prefetch_tile(CUtensorMap const& a_map, CUtensorMap const& b_map,
    Storage& storage, TensorA& sA, TensorB& sB, uint64_t sequence, int k_start,
    int m_start, int n_start, int rank)
{
    int const stage = static_cast<int>(sequence % Stages);
    int const phase = static_cast<int>((sequence / Stages) & 1);
    if constexpr (Clustered)
    {
        constexpr uint16_t multicast_mask = (uint16_t(1) << ClusterM) - 1;
        auto& loaded = storage.mainloop.manual.loaded[stage];
        auto& ready = storage.multicast_ready[stage];
        constexpr uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
        Barrier::arrive_and_expect_tx(&loaded, (TileM + TileN) * TileK);
        for (int k = 0; k < TileK; k += 128)
            cute::SM90_TMA_LOAD_2D::copy(
                &a_map, &loaded, hint, &sA(0, k, stage), k_start + k, m_start);

        // Each rank signals every CTA before any rank starts its B multicast.
        Barrier::arrive(&ready);
        for (int target = 0; target < ClusterM; ++target)
            if (target != rank)
                Barrier::arrive(&ready, static_cast<uint32_t>(target), 1);
        Barrier::wait(&ready, phase);
        if constexpr (kClusterFullBMulticast && ClusterM >= 8)
        {
            if (rank == 0)
                for (int k = 0; k < TileK; k += 128)
                    cute::SM90_TMA_LOAD_MULTICAST_2D::copy(
                        &b_map, &loaded, multicast_mask, hint, &sB(0, k, stage), k_start + k, n_start);
        }
        else
        {
            int const n_offset = rank * (TileN / ClusterM);
            for (int k = 0; k < TileK; k += 128)
                cute::SM90_TMA_LOAD_MULTICAST_2D::copy(
                    &b_map, &loaded, multicast_mask, hint, &sB(n_offset, k, stage),
                    k_start + k, n_start + n_offset);
        }
    }
    else
    {
        native_tma_prefetch<TileM, TileN, TileK, false>(a_map, b_map,
            storage.mainloop.manual.loaded[stage], storage.mainloop.manual.released[stage], phase,
            &sA(0, 0, stage), &sB(0, 0, stage), m_start, n_start, k_start);
    }
}

template <int Stages, int TileK, int ClusterM, int TileN, class TensorA, class TensorB>
__device__ __forceinline__ void prefetch_tile_cutlass(CUtensorMap const& a_map, CUtensorMap const& b_map,
    TmaPipeline<Stages>& pipeline, typename TmaPipeline<Stages>::PipelineState& producer_state,
    TensorA& sA, TensorB& sB, uint64_t sequence, int k_start,
    int m_start, int n_start, int rank)
{
    pipeline.producer_acquire(producer_state);
    auto* const barrier = reinterpret_cast<uint64_t*>(pipeline.producer_get_barrier(producer_state));
    int const stage = static_cast<int>(producer_state.index());
    constexpr uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
    constexpr uint16_t multicast_mask = (uint16_t(1) << ClusterM) - 1;
    for (int k = 0; k < TileK; k += 128)
    {
        cute::SM90_TMA_LOAD_2D::copy(&a_map, barrier, hint,
            &sA(0, k, stage), k_start + k, m_start);
        if constexpr ((kFullBMulticast && ClusterM == 2)
            || (kClusterFullBMulticast && ClusterM >= 8))
        {
            if (rank == 0)
                cute::SM90_TMA_LOAD_MULTICAST_2D::copy(&b_map, barrier, multicast_mask, hint,
                    &sB(0, k, stage), k_start + k, n_start);
        }
        else
        {
            int const n_offset = rank * (TileN / ClusterM);
            cute::SM90_TMA_LOAD_MULTICAST_2D::copy(&b_map, barrier, multicast_mask, hint,
                &sB(n_offset, k, stage), k_start + k, n_start + n_offset);
        }
    }
    ++producer_state;
}

template <int Stages, bool Clustered, bool FixedShape, bool Raster = kDefaultRaster,
    int TileM = kTileM, int AScalePolicy = kAScaleGlobal, int OutputStages = kOutputStages,
    int TileK = kTileK, bool FullM = false, int ClusterM = 2, int TileN = kTileN>
__device__ __forceinline__ void native_sm90_pingpong_body(int M, int N, int K,
    float const* SFA, float const* SFB, CUtensorMap const& a_map,
    CUtensorMap const& b_map, CUtensorMap const& c_map,
    PingpongStorage<Stages, TileM, AScalePolicy, OutputStages, TileK, TileN>& storage)
{
    static_assert(AScalePolicy == kAScaleGlobal || Clustered);
    using Pipeline = TmaPipeline<Stages>;
    auto sA = cute::make_tensor(cute::make_smem_ptr(storage.a), SmemLayoutA<Stages, TileM, TileK>{});
    auto sB = cute::make_tensor(cute::make_smem_ptr(storage.b), SmemLayoutB<Stages, TileK, TileN>{});

    constexpr int cluster_m = Clustered ? ClusterM : 1;
    static_assert(!Clustered || ClusterM == 2 || ClusterM == 4 || ClusterM == 8 || ClusterM == 16);
    int const warp_group_idx = __shfl_sync(0xffffffff, static_cast<int>(threadIdx.x / 128), 0);
    int const role = warp_group_idx - 1;
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
    typename Pipeline::Params pipeline_params;
    pipeline_params.role = role < 0 ? Pipeline::ThreadCategory::Producer
                                    : Pipeline::ThreadCategory::Consumer;
    pipeline_params.is_leader = threadIdx.x == 0;
    pipeline_params.num_consumers = kConsumerThreads;
    pipeline_params.num_producers = 1;
    pipeline_params.transaction_bytes = (TileM + TileN) * TileK;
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
    int const n_tiles = FixedShape ? 4096 / TileN : N / TileN;
    int const k_tiles = FixedShape ? 4096 / TileK : K / TileK;
    int const rank = Clustered ? __shfl_sync(0xffffffff, static_cast<int>(cute::block_rank_in_cluster()), 0) : 0;
    uint64_t const first_pair = blockIdx.x / cluster_m;
    uint64_t const pair_stride = gridDim.x / cluster_m;
    uint64_t const total_jobs = static_cast<uint64_t>(m_tiles / cluster_m) * n_tiles;
    uint64_t const total_pairs = total_jobs / kConsumerGroups;
    uint64_t const round_limit = (Clustered && kGridStride) ? total_jobs : total_pairs;
    uint64_t const round_step = (Clustered && kGridStride) ? kConsumerGroups * pair_stride : pair_stride;

    if (threadIdx.x == 0)
    {
        if constexpr (!(Clustered && kUseCutlassPipeline))
        {
            for (int stage = 0; stage < Stages; ++stage)
            {
                Barrier::init(&storage.mainloop.manual.loaded[stage], 1);
                Barrier::init(&storage.mainloop.manual.released[stage], 1);
                if constexpr (Clustered)
                    Barrier::init(&storage.multicast_ready[stage], cluster_m);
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
        if constexpr (TileM == 64 && kCompactRegs && kConsumerGroups == 1)
            cutlass::arch::warpgroup_reg_dealloc<40>();
        else
            cutlass::arch::warpgroup_reg_dealloc<40>();
        if (threadIdx.x == 0)
        {
            uint64_t sequence = 0;
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
            auto producer_state = cutlass::make_producer_start_state<Pipeline>();
#endif
            for (uint64_t round_base = first_pair; round_base < round_limit; round_base += round_step)
            {
                for (int wg = 0; wg < kConsumerGroups; ++wg)
                {
                    int m_start = 0;
                    int n_start = 0;
                    uint64_t job;
#if defined(MYGEMM_NATIVE_PINGPONG_GRID_STRIDE)
                    if constexpr (Clustered)
                    {
                        uint64_t const wave_base = round_base - first_pair;
                        if constexpr (Raster && kConsumerGroups == 2)
                        {
                            if ((m_tiles < 32 || n_tiles >= 64) && wave_base + 2 * pair_stride <= total_jobs)
                                job = wave_base + 2 * first_pair + static_cast<uint64_t>(wg);
                            else
                                job = round_base + static_cast<uint64_t>(wg) * pair_stride;
                        }
                        else
                        {
                            job = round_base + static_cast<uint64_t>(wg) * pair_stride;
                        }
                        if (job >= total_jobs)
                            continue;
                    }
                    else
                    {
                        if constexpr (kConsumerGroups == 1)
                            job = round_base;
                        else
                            job = round_base * 2 + wg;
                    }
#else
                    if constexpr (kConsumerGroups == 1)
                        job = round_base;
                    else if constexpr (Clustered)
                        job = pingpong_job<Raster>(round_base, pair_stride, first_pair, wg, total_pairs);
                    else
                        job = round_base * 2 + wg;
#endif
                    job_coordinates<Clustered, Raster, TileM, ClusterM, TileN>(job, m_tiles, n_tiles, rank, m_start, n_start);
                    for (int tile = 0; tile < k_tiles; ++tile, ++sequence)
                    {
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
                        if constexpr (Clustered)
                        {
                            prefetch_tile_cutlass<Stages, TileK, ClusterM, TileN>(a_map, b_map, mainloop_pipeline, producer_state,
                                sA, sB, sequence, tile * TileK, m_start, n_start, rank);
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
                            prefetch_tile<Stages, TileK, Clustered, TileM, ClusterM, TileN>(a_map, b_map, storage, sA, sB, sequence,
                                tile * TileK, m_start, n_start, rank);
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

    if constexpr (TileM == 64 && kCompactRegs && kConsumerGroups == 1)
        cutlass::arch::warpgroup_reg_alloc<216>();
    else
        cutlass::arch::warpgroup_reg_alloc<232>();
    TiledMma tiled_mma;
    int const consumer_tid = (threadIdx.x - kProducerThreads) % kConsumerThreads;
    auto thread_mma = tiled_mma.get_slice(consumer_tid);
    auto tCsA = thread_mma.partition_A(sA);
    auto tCsB = thread_mma.partition_B(sB);
    auto tCrA = thread_mma.make_fragment_A(tCsA);
    auto tCrB = thread_mma.make_fragment_B(tCsB);
    auto accum = cute::partition_fragment_C(tiled_mma,
        cute::make_shape(cute::Int<TileM>{}, cute::Int<TileN>{}));
    auto identity = cute::make_identity_tensor(
        cute::make_shape(cute::Int<TileM>{}, cute::Int<TileN>{}));
    auto thread_identity = thread_mma.partition_C(identity);
#if defined(MYGEMM_NATIVE_PINGPONG_STMATRIX)
    auto atom = cute::make_tiled_copy_C_atom(
        cute::Copy_Atom<cute::SM90_U32x4_STSM_N, cutlass::half_t>{}, tiled_mma);
    auto tiled_r2s = cute::make_tiled_copy_S(
        cute::Copy_Atom<cute::SM90_U32x4_STSM_N, cutlass::bfloat16_t>{}, atom);
    auto thread_r2s = tiled_r2s.get_slice(consumer_tid);
    auto converted = cute::make_fragment_like<cutlass::bfloat16_t>(accum);
    auto converted_pairs = cute::recast<__nv_bfloat162>(converted);
    using OutLayout = decltype(cute::composition(cute::Swizzle<3, 3, 3>{},
        cute::Layout<cute::Shape<cute::Int<TileM>, cute::_64>,
            cute::Stride<cute::_64, cute::_1>>{}));
#if defined(MYGEMM_NATIVE_PINGPONG_SMALL_EPILOGUE)
    using SmallOutLayout = decltype(cute::composition(cute::Swizzle<2, 3, 3>{},
        cute::Layout<cute::Shape<cute::_64, cute::_32>,
            cute::Stride<cute::_32, cute::_1>>{}));
#endif
#endif

    int const wg = role;
    int const epilogue_barrier = kEpilogueBarrierBase + wg;
    uint64_t pair_iteration = 0;
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
    auto consumer_read_state = typename Pipeline::PipelineState{};
    consumer_read_state.advance(wg * k_tiles);
    auto consumer_release_state = consumer_read_state;
#endif
    auto wait_for_stage = [&](uint64_t sequence) {
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
        if constexpr (Clustered)
        {
#if defined(MYGEMM_NATIVE_PINGPONG_TRYWAIT)
            auto token = mainloop_pipeline.consumer_try_wait(consumer_read_state);
            mainloop_pipeline.consumer_wait(consumer_read_state, token);
#else
            mainloop_pipeline.consumer_wait(consumer_read_state);
#endif
#if defined(MYGEMM_NATIVE_PINGPONG_DIRECT_STAGE)
            return static_cast<int>(consumer_read_state.index());
#else
            return __shfl_sync(0xffffffff, static_cast<int>(consumer_read_state.index()), 0);
#endif
        }
#endif
        int const stage = static_cast<int>(sequence % Stages);
        int const phase = static_cast<int>((sequence / Stages) & 1);
        Barrier::wait(&storage.mainloop.manual.loaded[stage], phase);
        return stage;
    };
    for (uint64_t round_base = first_pair; round_base < round_limit; round_base += round_step)
    {
        uint64_t job;
#if defined(MYGEMM_NATIVE_PINGPONG_GRID_STRIDE)
        if constexpr (Clustered)
        {
            uint64_t const wave_base = round_base - first_pair;
            if constexpr (Raster && kConsumerGroups == 2)
            {
                if ((m_tiles < 32 || n_tiles >= 64) && wave_base + 2 * pair_stride <= total_jobs)
                    job = wave_base + 2 * first_pair + static_cast<uint64_t>(wg);
                else
                    job = round_base + static_cast<uint64_t>(wg) * pair_stride;
            }
            else
            {
                job = round_base + static_cast<uint64_t>(wg) * pair_stride;
            }
            if (job >= total_jobs)
                continue;
        }
        else
        {
            if constexpr (kConsumerGroups == 1)
                job = round_base;
            else
                job = round_base * 2 + wg;
        }
#else
        if constexpr (kConsumerGroups == 1)
            job = round_base;
        else if constexpr (Clustered)
            job = pingpong_job<Raster>(round_base, pair_stride, first_pair, wg, total_pairs);
        else
            job = round_base * 2 + wg;
#endif
        int m_start = 0;
        int n_start = 0;
        job_coordinates<Clustered, Raster, TileM, ClusterM, TileN>(job, m_tiles, n_tiles, rank, m_start, n_start);

        if constexpr (kConsumerGroups > 1)
            math_order.wait();
#if defined(MYGEMM_NATIVE_PINGPONG_MMA_PROLOGUE)
        uint64_t first_sequence = 0;
        if constexpr (!(Clustered && kUseCutlassPipeline))
            first_sequence = pair_iteration * (kConsumerGroups * k_tiles) + wg * k_tiles;
        int const first_stage = wait_for_stage(first_sequence);
        cute::warpgroup_fence_operand(accum);
        cute::warpgroup_arrive();
#pragma unroll
        for (int k_block = 0; k_block < cute::size<2>(tCrA); ++k_block)
        {
            tiled_mma.accumulate_ = k_block == 0
                ? cute::GMMA::ScaleOut::Zero
                : cute::GMMA::ScaleOut::One;
            cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_block, first_stage),
                tCrB(cute::_, cute::_, k_block, first_stage), accum);
        }
        cute::warpgroup_commit_batch();
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
        if constexpr (Clustered)
            ++consumer_read_state;
#endif
        constexpr int first_hot_tile = 1;
#else
        constexpr int first_hot_tile = 0;
#endif
#if defined(MYGEMM_NATIVE_PINGPONG_MMA_PROLOGUE)
        tiled_mma.accumulate_ = cute::GMMA::ScaleOut::One;
#endif
#pragma unroll 1
        for (int tile = first_hot_tile; tile < k_tiles; ++tile)
        {
            uint64_t sequence = 0;
            if constexpr (!(Clustered && kUseCutlassPipeline))
                sequence = pair_iteration * (kConsumerGroups * k_tiles) + wg * k_tiles + tile;
            int const stage = wait_for_stage(sequence);

            cute::warpgroup_fence_operand(accum);
            cute::warpgroup_arrive();
#pragma unroll
            for (int k_block = 0; k_block < cute::size<2>(tCrA); ++k_block)
            {
#if !defined(MYGEMM_NATIVE_PINGPONG_MMA_PROLOGUE)
                tiled_mma.accumulate_ = tile == 0 && k_block == 0
                    ? cute::GMMA::ScaleOut::Zero
                    : cute::GMMA::ScaleOut::One;
#endif
                cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_block, stage),
                    tCrB(cute::_, cute::_, k_block, stage), accum);
            }
            cute::warpgroup_commit_batch();

#if defined(MYGEMM_NATIVE_PINGPONG_MMA_PROLOGUE)
            cute::warpgroup_wait<1>();
#if defined(MYGEMM_NATIVE_WGMMA_WAIT_FENCE)
            cute::warpgroup_fence_operand(accum);
#endif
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
#else
            if (tile > 0)
            {
                cute::warpgroup_wait<1>();
#if defined(MYGEMM_NATIVE_WGMMA_WAIT_FENCE)
                cute::warpgroup_fence_operand(accum);
#endif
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
#endif
        }

        if constexpr (kConsumerGroups > 1)
            math_order.arrive();
        cute::warpgroup_wait<0>();
#if defined(MYGEMM_NATIVE_WGMMA_WAIT_FENCE)
        cute::warpgroup_fence_operand(accum);
#endif
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
        if constexpr (Clustered)
            mainloop_pipeline.consumer_release(consumer_release_state);
        else
#endif
        {
            uint64_t const last_sequence = pair_iteration * (kConsumerGroups * k_tiles) + wg * k_tiles + k_tiles - 1;
            if ((threadIdx.x - kProducerThreads) % kConsumerThreads == 0)
                Barrier::arrive(&storage.mainloop.manual.released[last_sequence % Stages]);
        }
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
        if constexpr (Clustered)
        {
            ++consumer_release_state;
            consumer_read_state.advance((kConsumerGroups - 1) * k_tiles);
            consumer_release_state.advance((kConsumerGroups - 1) * k_tiles);
        }
#endif

#if defined(MYGEMM_NATIVE_PINGPONG_SCALE_REGS)
        float scale_a_registers[TileM / 64][2];
        float2 scale_b_registers[TileN / kNHalf][8];
#pragma unroll
        for (int m_fragment = 0; m_fragment < TileM / 64; ++m_fragment)
        {
#pragma unroll
            for (int row = 0; row < 2; ++row)
            {
                auto const coordinate = thread_identity(m_fragment * 64 + row * 2);
                int const global_m = m_start + cute::get<0>(coordinate);
                scale_a_registers[m_fragment][row]
                    = (FullM || global_m < M) ? __ldg(SFA + global_m) : 0.0f;
            }
        }
#pragma unroll
        for (int half = 0; half < TileN / kNHalf; ++half)
        {
#pragma unroll
            for (int column_pair = 0; column_pair < 8; ++column_pair)
            {
                auto const coordinate = thread_identity(half * 32 + column_pair * 4);
                int const local_n = cute::get<1>(coordinate);
                scale_b_registers[half][column_pair] =
                    __ldg(reinterpret_cast<float2 const*>(SFB + n_start + local_n));
            }
        }
        if constexpr (kConsumerGroups > 1)
            math_order.wait();
#else
        if constexpr (kConsumerGroups > 1)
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
                    storage.a_scale_cache.values[wg][scale_lane]
                        = (FullM || global_m < M) ? SFA[global_m] : 0.0f;
                }
            }
            for (int local_n = scale_lane; local_n < TileN; local_n += kConsumerThreads)
                storage.b_scale[local_n] = SFB[n_start + local_n];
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
                    a_scale_cache[m_fragment][i / 2]
                        = (FullM || global_m < M) ? SFA[global_m] : 0.0f;
                }
            }
        }
#endif
#if defined(MYGEMM_NATIVE_PINGPONG_SMALL_EPILOGUE)
        int const leader = kProducerThreads + wg * kConsumerThreads;
        constexpr int chunks_per_m_fragment = TileN / 32;
        constexpr int chunk_count = (TileM / 64) * chunks_per_m_fragment;
#pragma unroll
        for (int m_fragment = 0; m_fragment < TileM / 64; ++m_fragment)
        {
#pragma unroll
            for (int n_chunk = 0; n_chunk < chunks_per_m_fragment; ++n_chunk)
            {
                int const chunk_id = m_fragment * chunks_per_m_fragment + n_chunk;
                auto* const shared_output = storage.output[chunk_id % OutputStages];
                if (chunk_id >= OutputStages)
                {
                    if (threadIdx.x == leader)
                    {
                        if constexpr (OutputStages == 1)
                            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                        else
                            asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                    }
                    cutlass::arch::NamedBarrier::sync(kConsumerThreads, epilogue_barrier);
                }
#pragma unroll
                for (int i = 0; i < 16; i += 2)
                {
                    int const index = m_fragment * 64 + n_chunk * 16 + i;
                    auto const coordinate = thread_identity(index);
                    int const local_m = cute::get<0>(coordinate);
                    int const local_n = cute::get<1>(coordinate);
                    int const global_m = m_start + local_m;
                    int const global_n = n_start + local_n;
                    float value0 = 0.0f;
                    float value1 = 0.0f;
                    if (FullM || global_m < M)
                    {
                        float scale_a;
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE_REGS)
                        scale_a = scale_a_registers[m_fragment][(i / 2) & 1];
#else
                        if constexpr (AScalePolicy == kAScaleShared)
                            scale_a = storage.a_scale_cache.values[wg][local_m];
                        else if constexpr (AScalePolicy == kAScaleRegister)
                            scale_a = a_scale_cache[m_fragment][((n_chunk % 2) * 16 + i) / 2];
                        else
                            scale_a = SFA[global_m];
#endif
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE_REGS)
                        float2 const scale_b = scale_b_registers[n_chunk / 2][(n_chunk % 2) * 4 + i / 4];
                        value0 = (static_cast<float>(accum(index)) * scale_a) * scale_b.x;
                        value1 = (static_cast<float>(accum(index + 1)) * scale_a) * scale_b.y;
#elif defined(MYGEMM_NATIVE_PINGPONG_SCALE)
                        float2 scale_b;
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
                        value0 = (static_cast<float>(accum(index)) * scale_a) * scale_b.x;
                        value1 = (static_cast<float>(accum(index + 1)) * scale_a) * scale_b.y;
#endif
                    }
                    converted_pairs(index / 2) = __floats2bfloat162_rn(value0, value1);
                }

                auto sD = cute::make_tensor(cute::make_smem_ptr(
                    reinterpret_cast<cutlass::bfloat16_t*>(shared_output)), SmallOutLayout{});
                auto dst = thread_r2s.partition_D(sD);
                auto source_chunk = cute::make_tensor(converted.data() + m_fragment * 64 + n_chunk * 16,
                    cute::make_layout(cute::make_shape(cute::_8{}, cute::_1{}, cute::Int<2>{}),
                        cute::make_stride(cute::_1{}, cute::_64{}, cute::_8{})));
                CUTE_STATIC_ASSERT_V(cute::size<0>(dst) == cute::_8{});
                CUTE_STATIC_ASSERT_V(cute::size<1>(dst) == cute::_1{});
                CUTE_STATIC_ASSERT_V(cute::size<2>(dst) == cute::Int<2>{});
                CUTE_STATIC_ASSERT_V(cute::size<0>(source_chunk) == cute::size<0>(dst));
                CUTE_STATIC_ASSERT_V(cute::size<1>(source_chunk) == cute::size<1>(dst));
                CUTE_STATIC_ASSERT_V(cute::size<2>(source_chunk) == cute::size<2>(dst));
                cute::copy(tiled_r2s, source_chunk, dst);

                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                cutlass::arch::NamedBarrier::sync(kConsumerThreads, epilogue_barrier);
                if (threadIdx.x == leader)
                {
                    cute::SM90_TMA_STORE_2D::copy(&c_map, shared_output,
                        n_start + n_chunk * 32, m_start + m_fragment * 64);
                    cute::tma_store_arrive();
                    if (chunk_id + 1 == chunk_count)
                        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                }
            }
        }
        cutlass::arch::NamedBarrier::sync(kConsumerThreads, epilogue_barrier);
#else
#pragma unroll
        for (int n_half = 0; n_half < TileN / kNHalf; ++n_half)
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
                    float value0 = 0.0f;
                    float value1 = 0.0f;
                    if (FullM || global_m < M)
                    {
                        float scale_a;
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE_REGS)
                        scale_a = scale_a_registers[m_fragment][(i / 2) & 1];
#else
                        if constexpr (AScalePolicy == kAScaleShared)
                            scale_a = storage.a_scale_cache.values[wg][local_m];
                        else if constexpr (AScalePolicy == kAScaleRegister)
                            scale_a = a_scale_cache[m_fragment][i / 2];
                        else
                            scale_a = SFA[global_m];
#endif
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE_REGS)
                        float2 const scale_b = scale_b_registers[n_half][i / 4];
                        value0 = (static_cast<float>(accum(index)) * scale_a) * scale_b.x;
                        value1 = (static_cast<float>(accum(index + 1)) * scale_a) * scale_b.y;
#elif defined(MYGEMM_NATIVE_PINGPONG_SCALE)
                        float2 scale_b;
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
                        value0 = (static_cast<float>(accum(index)) * scale_a) * scale_b.x;
                        value1 = (static_cast<float>(accum(index + 1)) * scale_a) * scale_b.y;
#endif
#if defined(MYGEMM_NATIVE_PINGPONG_STMATRIX)
                        if constexpr (TileN != 128)
                        {
                            auto* destination = reinterpret_cast<__nv_bfloat162*>(shared_output
                                + swizzle_128_byte_offset(local_m, local_n));
                            *destination = __floats2bfloat162_rn(value0, value1);
                        }
#else
                        auto* destination = reinterpret_cast<__nv_bfloat162*>(shared_output
                            + swizzle_128_byte_offset(local_m, local_n));
                        *destination = __floats2bfloat162_rn(value0, value1);
#endif
                    }
#if defined(MYGEMM_NATIVE_PINGPONG_STMATRIX)
                    if constexpr (TileN == 128)
                        converted_pairs(index / 2) = __floats2bfloat162_rn(value0, value1);
#endif
                }
            }

#if defined(MYGEMM_NATIVE_PINGPONG_STMATRIX)
            if constexpr (TileN == 128)
            {
                auto sD = cute::make_tensor(cute::make_smem_ptr(
                    reinterpret_cast<cutlass::bfloat16_t*>(shared_output)), OutLayout{});
                auto dst = thread_r2s.partition_D(sD);
                // Retile_S keeps all eight N groups inside V; expose them before splitting N.
                auto stmatrix_source = cute::make_tensor(converted.data(), cute::make_layout(
                    cute::make_shape(cute::_8{}, cute::Int<TileM / 64>{}, cute::_8{}),
                    cute::make_stride(cute::_1{}, cute::_64{}, cute::_8{})));
                CUTE_STATIC_ASSERT_V(cute::size<0>(stmatrix_source) == cute::size<0>(dst));
                CUTE_STATIC_ASSERT_V(cute::size<1>(stmatrix_source) == cute::size<1>(dst));
                CUTE_STATIC_ASSERT_V(cute::size<2>(stmatrix_source) == cute::Int<2>{} * cute::size<2>(dst));
#pragma unroll
                for (int n = 0; n < cute::size<2>(dst); ++n)
                {
                    cute::copy(tiled_r2s,
                        stmatrix_source(cute::_, cute::_, n_half * cute::size<2>(dst) + n),
                        dst(cute::_, cute::_, n));
                }
            }
#endif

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
#endif
        if constexpr (kConsumerGroups > 1)
            math_order.arrive();
        ++pair_iteration;
    }

    int const leader = kProducerThreads + wg * kConsumerThreads;
    if (threadIdx.x == leader)
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    cutlass::arch::NamedBarrier::sync(kConsumerThreads, epilogue_barrier);
}


} // namespace deepseek_gemm::h100_experiment::native_sm90_pingpong_detail
