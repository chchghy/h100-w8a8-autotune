#include "native_sm90_pingpong.cuh"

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
#include <stdexcept>

namespace deepseek_gemm::h100_experiment
{
namespace
{
namespace cute = ::cute;

constexpr int kTileM = 128;
constexpr int kTileN = 128;
constexpr int kTileK = 128;
constexpr int kStages = 6;
constexpr int kProducerThreads = 128;
constexpr int kConsumerThreads = 128;
constexpr int kThreads = kProducerThreads + 2 * kConsumerThreads;
constexpr int kN = 4096;
constexpr int kK = 4096;
constexpr int kTilesK = kK / kTileK;
constexpr int kNHalf = 64;
constexpr int kEpilogueBarrierBase = 1;
#if defined(MYGEMM_NATIVE_PINGPONG_STORE2)
constexpr int kOutputStages = 2;
#else
constexpr int kOutputStages = 1;
#endif

using SmemLayoutAtom = cute::GMMA::Layout_K_SW128_Atom<int8_t>;
using SmemLayoutA = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileK>{}, cute::Int<kStages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
using SmemLayoutB = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<kTileN>{}, cute::Int<kTileK>{}, cute::Int<kStages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
using MmaAtom = cute::MMA_Atom<cute::SM90_64x128x32_S32S8S8_SS_TN>;
using WarpgroupLayout = cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>;
using TiledMma = decltype(cute::make_tiled_mma(MmaAtom{}, WarpgroupLayout{}));
using MathOrderBarrier = cutlass::OrderedSequenceBarrier<2, 2>;
using Barrier = cutlass::arch::ClusterTransactionBarrier;
using TmaPipeline = cutlass::PipelineTmaAsync<kStages>;

#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
constexpr bool kUseCutlassPipeline = true;
#else
constexpr bool kUseCutlassPipeline = false;
#endif

static_assert(cute::cosize_v<SmemLayoutA> == kTileM * kTileK * kStages);
static_assert(cute::cosize_v<SmemLayoutB> == kTileN * kTileK * kStages);
static_assert(cute::size(TiledMma{}) == kConsumerThreads);

struct alignas(8) ManualPipelineStorage
{
    uint64_t loaded[kStages];
    uint64_t released[kStages];
};

union alignas(16) MainloopPipelineStorage
{
    ManualPipelineStorage manual;
    TmaPipeline::SharedStorage cutlass;
};

struct alignas(128) PingpongStorage
{
    alignas(128) int8_t a[kTileM * kTileK * kStages];
    alignas(128) int8_t b[kTileN * kTileK * kStages];
    alignas(128) uint8_t output[kOutputStages][kTileM * kNHalf * sizeof(__nv_bfloat16)];
    MainloopPipelineStorage mainloop;
    alignas(8) uint64_t multicast_ready[kStages];
    alignas(16) MathOrderBarrier::SharedStorage math_order;
};
static_assert(offsetof(PingpongStorage, output) % 1024 == 0);

__device__ __forceinline__ int swizzle_128_byte_offset(int local_m, int local_n)
{
    int const byte = local_m * 128 + (local_n % kNHalf) * sizeof(__nv_bfloat16);
    return byte ^ ((byte >> 3) & 0x70);
}

template <bool Clustered>
__device__ __forceinline__ void job_coordinates(uint64_t job, int m_tiles, int rank, int& m_start, int& n_start)
{
    constexpr int cluster_m = Clustered ? 2 : 1;
    int const m_groups = m_tiles / cluster_m;
    m_start = (static_cast<int>(job % m_groups) * cluster_m + rank) * kTileM;
    n_start = static_cast<int>(job / m_groups) * kTileN;
}

template <bool Clustered, class TensorA, class TensorB>
__device__ __forceinline__ void prefetch_tile(CUtensorMap const& a_map, CUtensorMap const& b_map,
    PingpongStorage& storage, TensorA& sA, TensorB& sB, uint64_t sequence, int m_start, int n_start, int rank)
{
    int const stage = static_cast<int>(sequence % kStages);
    int const phase = static_cast<int>((sequence / kStages) & 1);
    int const k_start = static_cast<int>(sequence % kTilesK) * kTileK;
    if constexpr (Clustered)
    {
        auto& loaded = storage.mainloop.manual.loaded[stage];
        auto& ready = storage.multicast_ready[stage];
        constexpr uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
        Barrier::arrive_and_expect_tx(&loaded, (kTileM + kTileN) * kTileK);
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
        native_tma_prefetch<kTileM, kTileN, kTileK, false>(a_map, b_map,
            storage.mainloop.manual.loaded[stage], storage.mainloop.manual.released[stage], phase,
            &sA(0, 0, stage), &sB(0, 0, stage), m_start, n_start, k_start);
    }
}

template <class TensorA, class TensorB>
__device__ __forceinline__ void prefetch_tile_cutlass(CUtensorMap const& a_map, CUtensorMap const& b_map,
    TmaPipeline& pipeline, TmaPipeline::PipelineState& producer_state,
    TensorA& sA, TensorB& sB, uint64_t sequence, int m_start, int n_start, int rank)
{
    pipeline.producer_acquire(producer_state);
    auto* const barrier = reinterpret_cast<uint64_t*>(pipeline.producer_get_barrier(producer_state));
    int const stage = static_cast<int>(producer_state.index());
    int const k_start = static_cast<int>(sequence % kTilesK) * kTileK;
    constexpr uint64_t hint = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
    cute::SM90_TMA_LOAD_2D::copy(&a_map, barrier, hint,
        &sA(0, 0, stage), k_start, m_start);
    int const n_offset = rank * (kTileN / 2);
    cute::SM90_TMA_LOAD_MULTICAST_2D::copy(&b_map, barrier, 0x3, hint,
        &sB(n_offset, 0, stage), k_start, n_start + n_offset);
    ++producer_state;
}

template <bool Clustered>
__global__ __launch_bounds__(kThreads, 1) void native_sm90_pingpong_kernel(int M,
    float const* SFA, float const* SFB, const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map, const __grid_constant__ CUtensorMap c_map)
{
    extern __shared__ __align__(1024) unsigned char dynamic_shared[];
    auto& storage = *reinterpret_cast<PingpongStorage*>(dynamic_shared);
    auto sA = cute::make_tensor(cute::make_smem_ptr(storage.a), SmemLayoutA{});
    auto sB = cute::make_tensor(cute::make_smem_ptr(storage.b), SmemLayoutB{});

    constexpr int cluster_m = Clustered ? 2 : 1;
    int const role = threadIdx.x < kProducerThreads ? -1
        : static_cast<int>((threadIdx.x - kProducerThreads) / kConsumerThreads);
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
    typename TmaPipeline::Params pipeline_params;
    pipeline_params.role = role < 0 ? TmaPipeline::ThreadCategory::Producer
                                    : TmaPipeline::ThreadCategory::Consumer;
    pipeline_params.is_leader = threadIdx.x == 0;
    pipeline_params.num_consumers = kConsumerThreads;
    pipeline_params.num_producers = 1;
    pipeline_params.transaction_bytes = (kTileM + kTileN) * kTileK;
    using ClusterShape = cute::Shape<cute::Int<cluster_m>, cute::_1, cute::_1>;
    using InitPipeline = cute::conditional_t<Clustered, cute::true_type, cute::false_type>;
    TmaPipeline mainloop_pipeline(storage.mainloop.cutlass, pipeline_params, ClusterShape{},
        InitPipeline{}, InitPipeline{});
#endif
    typename MathOrderBarrier::Params order_params;
    order_params.group_id = role < 0 ? 0 : static_cast<uint32_t>(role);
    order_params.group_size = kConsumerThreads;
    MathOrderBarrier math_order(storage.math_order, order_params);

    int const m_tiles = static_cast<int>((static_cast<uint64_t>(M) + kTileM - 1) / kTileM);
    int const n_tiles = kN / kTileN;
    int const rank = Clustered ? static_cast<int>(cute::block_rank_in_cluster()) : 0;
    uint64_t const first_pair = blockIdx.x / cluster_m;
    uint64_t const pair_stride = gridDim.x / cluster_m;
    uint64_t const total_jobs = static_cast<uint64_t>(m_tiles / cluster_m) * n_tiles;
    uint64_t const total_pairs = total_jobs / 2;

    if (threadIdx.x == 0)
    {
        if constexpr (!(Clustered && kUseCutlassPipeline))
        {
            for (int stage = 0; stage < kStages; ++stage)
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
            auto producer_state = cutlass::make_producer_start_state<TmaPipeline>();
#endif
            for (uint64_t pair = first_pair; pair < total_pairs; pair += pair_stride)
            {
                for (int wg = 0; wg < 2; ++wg)
                {
                    int m_start = 0;
                    int n_start = 0;
                    job_coordinates<Clustered>(pair * 2 + wg, m_tiles, rank, m_start, n_start);
                    for (int tile = 0; tile < kTilesK; ++tile, ++sequence)
                    {
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
                        if constexpr (Clustered)
                        {
                            prefetch_tile_cutlass(a_map, b_map, mainloop_pipeline, producer_state,
                                sA, sB, sequence, m_start, n_start, rank);
                        }
                        else
#endif
                        {
                            if (sequence >= kStages)
                            {
                                int const stage = static_cast<int>(sequence % kStages);
                                int const phase = static_cast<int>(((sequence / kStages) - 1) & 1);
                                Barrier::wait(&storage.mainloop.manual.released[stage], phase);
                            }
                            prefetch_tile<Clustered>(a_map, b_map, storage, sA, sB, sequence,
                                m_start, n_start, rank);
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
        cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}));
    auto identity = cute::make_identity_tensor(
        cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}));
    auto thread_identity = thread_mma.partition_C(identity);

    int const wg = role;
    int const epilogue_barrier = kEpilogueBarrierBase + wg;
    uint64_t pair_iteration = 0;
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
    auto consumer_read_state = TmaPipeline::PipelineState{};
    consumer_read_state.advance(wg * kTilesK);
    auto consumer_release_state = consumer_read_state;
#endif
    for (uint64_t pair = first_pair; pair < total_pairs; pair += pair_stride)
    {
        uint64_t const job = pair * 2 + wg;
        int m_start = 0;
        int n_start = 0;
        job_coordinates<Clustered>(job, m_tiles, rank, m_start, n_start);

        math_order.wait();
        for (int tile = 0; tile < kTilesK; ++tile)
        {
            uint64_t const sequence = pair_iteration * (2 * kTilesK) + wg * kTilesK + tile;
            int const stage = static_cast<int>(sequence % kStages);
            int const phase = static_cast<int>((sequence / kStages) & 1);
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
                    Barrier::arrive(&storage.mainloop.manual.released[(sequence - 1) % kStages]);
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
        uint64_t const last_sequence = pair_iteration * (2 * kTilesK) + wg * kTilesK + kTilesK - 1;
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
        if constexpr (Clustered)
            mainloop_pipeline.consumer_release(consumer_release_state);
        else
#endif
        if ((threadIdx.x - kProducerThreads) % kConsumerThreads == 0)
            Barrier::arrive(&storage.mainloop.manual.released[last_sequence % kStages]);
#if defined(MYGEMM_NATIVE_PINGPONG_CUTLASS_PIPELINE)
        if constexpr (Clustered)
        {
            ++consumer_release_state;
            consumer_read_state.advance(kTilesK);
            consumer_release_state.advance(kTilesK);
        }
#endif

        math_order.wait();
#pragma unroll
        for (int n_half = 0; n_half < 2; ++n_half)
        {
            auto* const shared_output = storage.output[n_half % kOutputStages];
#pragma unroll
            for (int m_fragment = 0; m_fragment < 2; ++m_fragment)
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
                        float const scale_a = SFA[global_m];
                        float2 const scale_b = make_float2(SFB[global_n], SFB[global_n + 1]);
                        float const value0 = (static_cast<float>(accum(index)) * scale_a) * scale_b.x;
                        float const value1 = (static_cast<float>(accum(index + 1)) * scale_a) * scale_b.y;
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
                if (kOutputStages == 1 || n_half == 1)
                    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
            // Separate shared stages let the first output store run during the second half's conversion.
            if (kOutputStages == 1 || n_half == 1)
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

void check_cuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template <bool Clustered>
void launch_pingpong(int m, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream)
{
    if (m <= 0 || a == nullptr || a_scale == nullptr || b == nullptr || b_scale == nullptr || output == nullptr)
        throw std::invalid_argument("native SM90 pingpong GEMM requires positive M and non-null pointers");
    if ((reinterpret_cast<uintptr_t>(a) & 15) != 0 || (reinterpret_cast<uintptr_t>(b) & 15) != 0
        || (reinterpret_cast<uintptr_t>(output) & 15) != 0
        || (reinterpret_cast<uintptr_t>(a_scale) & (alignof(float) - 1)) != 0
        || (reinterpret_cast<uintptr_t>(b_scale) & (alignof(float) - 1)) != 0)
        throw std::invalid_argument("native SM90 pingpong GEMM pointers do not meet tensor-map alignment");

    int device = -1;
    check_cuda(cudaGetDevice(&device));
    struct DeviceResources
    {
        int device = -1;
        cudaDeviceProp properties{};
        int active_blocks_per_sm = 0;
    };
    static thread_local DeviceResources resources;
    if (resources.device != device)
    {
        resources = {};
        resources.device = device;
        check_cuda(cudaGetDeviceProperties(&resources.properties, device));
    }
    auto const& properties = resources.properties;
    if (properties.major != 9 || properties.minor != 0)
        throw std::runtime_error("native SM90 pingpong GEMM requires an SM90 GPU");

    constexpr size_t shared_bytes = sizeof(PingpongStorage);
    auto kernel = native_sm90_pingpong_kernel<Clustered>;
    if (resources.active_blocks_per_sm == 0)
    {
        if (shared_bytes > static_cast<size_t>(properties.sharedMemPerBlockOptin))
            throw std::runtime_error("native SM90 pingpong GEMM exceeds the device shared-memory limit");
        check_cuda(cudaFuncSetAttribute(kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared_bytes)));
        check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resources.active_blocks_per_sm, kernel,
            kThreads, shared_bytes));
        if (resources.active_blocks_per_sm == 0)
            throw std::runtime_error("native SM90 pingpong GEMM cannot reside on the device");
    }

    uint64_t const m_tiles = (static_cast<uint64_t>(m) + kTileM - 1) / kTileM;
    uint64_t const total_pairs = m_tiles * (kN / kTileN) / 2;
    uint64_t const sm_blocks = static_cast<uint64_t>(properties.multiProcessorCount)
        * resources.active_blocks_per_sm;
    uint64_t const desired_blocks = Clustered ? (sm_blocks & ~uint64_t(1)) : sm_blocks;
    unsigned int const grid_x = static_cast<unsigned int>(total_pairs < desired_blocks ? total_pairs : desired_blocks);
    if (grid_x == 0 || grid_x > static_cast<unsigned int>(properties.maxGridSize[0]))
        throw std::runtime_error("native SM90 pingpong GEMM grid exceeds the device limit");

    auto const a_map = native_tensor_map<kK, kTileM, TmaTensor::A>(a, static_cast<uint64_t>(m));
    auto const b_map = native_tensor_map<kK, Clustered ? kTileN / 2 : kTileN, TmaTensor::B>(b, kN);
    auto const c_map = native_tensor_map<kN, kTileM, TmaTensor::C>(output, static_cast<uint64_t>(m));
    auto const sfa = static_cast<float const*>(a_scale);
    auto const sfb = static_cast<float const*>(b_scale);
    if constexpr (Clustered)
    {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {2, 1, 1};
        cudaLaunchConfig_t config{dim3(grid_x), dim3(kThreads), shared_bytes, stream, &attr, 1};
        check_cuda(cudaLaunchKernelEx(&config, kernel, m, sfa, sfb, a_map, b_map, c_map));
    }
    else
    {
        kernel<<<dim3(grid_x), dim3(kThreads), shared_bytes, stream>>>(m, sfa, sfb, a_map, b_map, c_map);
        check_cuda(cudaGetLastError());
    }
}

} // namespace

void native_sm90_pingpong_run(int m, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream)
{
#if defined(MYGEMM_NATIVE_PINGPONG_CLUSTER)
    if (native_sm90_pingpong_uses_cluster(m))
        return launch_pingpong<true>(m, a, a_scale, b, b_scale, output, stream);
#endif
    launch_pingpong<false>(m, a, a_scale, b, b_scale, output, stream);
}

} // namespace deepseek_gemm::h100_experiment
