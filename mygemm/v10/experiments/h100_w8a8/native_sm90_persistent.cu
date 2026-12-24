#include "native_sm90_persistent.cuh"

#include "native_sm90_tma.cuh"

#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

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
constexpr int kStages = 3;
constexpr int kConsumerThreads = 256;
constexpr int kThreads = kConsumerThreads + 32;
constexpr int kN = 4096;
constexpr int kK = 4096;
constexpr int kTilesK = kK / kTileK;
constexpr int kNHalf = 64;

using SmemLayoutAtom = cute::GMMA::Layout_K_SW128_Atom<int8_t>;
using SmemLayoutA = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileK>{}, cute::Int<kStages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
using SmemLayoutB = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<kTileN>{}, cute::Int<kTileK>{}, cute::Int<kStages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
using MmaAtom = cute::MMA_Atom<cute::SM90_64x128x32_S32S8S8_SS_TN>;
using WarpgroupLayout = cute::Layout<cute::Shape<cute::Int<2>, cute::_1, cute::_1>>;
using TiledMma = decltype(cute::make_tiled_mma(MmaAtom{}, WarpgroupLayout{}));
using Barrier = cutlass::arch::ClusterTransactionBarrier;

static_assert(cute::cosize_v<SmemLayoutA> == kTileM * kTileK * kStages);
static_assert(cute::cosize_v<SmemLayoutB> == kTileN * kTileK * kStages);

struct alignas(128) PersistentStorage
{
    alignas(128) int8_t a[kTileM * kTileK * kStages];
    alignas(128) int8_t b[kTileN * kTileK * kStages];
    // Keep the SW128 epilogue's byte swizzle at phase zero (A+B ends on 1 KiB).
    alignas(128) uint8_t output[kTileM * kNHalf * sizeof(__nv_bfloat16)];
    alignas(8) uint64_t loaded[kStages];
    alignas(8) uint64_t released[kStages];
};
static_assert(offsetof(PersistentStorage, output) % 1024 == 0);

__device__ __forceinline__ int swizzle_128_byte_offset(int local_m, int local_n)
{
    int const byte = local_m * 128 + (local_n % kNHalf) * sizeof(__nv_bfloat16);
    return byte ^ ((byte >> 3) & 0x70);
}

__device__ __forceinline__ void job_coordinates(uint64_t job, int m_tiles, int& m_start, int& n_start)
{
    // M tiles vary fastest so adjacent persistent jobs retain B-tile locality.
    m_start = static_cast<int>(job % m_tiles) * kTileM;
    n_start = static_cast<int>(job / m_tiles) * kTileN;
}

template <class TensorA, class TensorB>
__device__ __forceinline__ void prefetch_tile(CUtensorMap const& a_map, CUtensorMap const& b_map,
    PersistentStorage& storage, TensorA& sA, TensorB& sB, uint64_t sequence, int m_start, int n_start)
{
    int const stage = static_cast<int>(sequence % kStages);
    int const phase = static_cast<int>((sequence / kStages) & 1);
    int const k_start = static_cast<int>(sequence % kTilesK) * kTileK;
    native_tma_prefetch<kTileM, kTileN, kTileK, false>(a_map, b_map,
        storage.loaded[stage], storage.released[0], phase,
        &sA(0, 0, stage), &sB(0, 0, stage), m_start, n_start, k_start);
}

__global__ __launch_bounds__(kThreads, 2) void native_sm90_persistent_kernel(int M, float const* SFA, float const* SFB,
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map, const __grid_constant__ CUtensorMap c_map)
{
    extern __shared__ __align__(1024) unsigned char dynamic_shared[];
    auto& storage = *reinterpret_cast<PersistentStorage*>(dynamic_shared);
    auto sA = cute::make_tensor(cute::make_smem_ptr(storage.a), SmemLayoutA{});
    auto sB = cute::make_tensor(cute::make_smem_ptr(storage.b), SmemLayoutB{});
    int const m_tiles = static_cast<int>((static_cast<uint64_t>(M) + kTileM - 1) / kTileM);
    int const n_tiles = kN / kTileN;
    uint64_t const total_jobs = static_cast<uint64_t>(m_tiles) * n_tiles;

    if (threadIdx.x == 0)
    {
        for (int stage = 0; stage < kStages; ++stage)
        {
            Barrier::init(&storage.loaded[stage], 1);
            Barrier::init(&storage.released[stage], 2);
        }
    }
    cutlass::arch::fence_barrier_init();
    __syncthreads();

    if (threadIdx.x >= kConsumerThreads)
    {
        if (threadIdx.x == kConsumerThreads)
        {
            uint64_t sequence = 0;
            for (uint64_t job = blockIdx.x; job < total_jobs; job += gridDim.x)
            {
                int m_start = 0;
                int n_start = 0;
                job_coordinates(job, m_tiles, m_start, n_start);
                for (int tile = 0; tile < kTilesK; ++tile, ++sequence)
                {
                    if (sequence >= kStages)
                    {
                        int const stage = static_cast<int>(sequence % kStages);
                        int const phase = static_cast<int>(((sequence / kStages) - 1) & 1);
                        Barrier::wait(&storage.released[stage], phase);
                    }
                    prefetch_tile(a_map, b_map, storage, sA, sB, sequence, m_start, n_start);
                }
            }
        }
        return;
    }

    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_slice(threadIdx.x);
    auto tCsA = thread_mma.partition_A(sA);
    auto tCsB = thread_mma.partition_B(sB);
    auto tCrA = thread_mma.make_fragment_A(tCsA);
    auto tCrB = thread_mma.make_fragment_B(tCsB);
    auto accum = cute::partition_fragment_C(tiled_mma,
        cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}));
    auto identity = cute::make_identity_tensor(
        cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}));
    auto thread_identity = thread_mma.partition_C(identity);

    uint64_t sequence = 0;
    for (uint64_t job = blockIdx.x; job < total_jobs; job += gridDim.x)
    {
        int m_start = 0;
        int n_start = 0;
        job_coordinates(job, m_tiles, m_start, n_start);

        for (int tile = 0; tile < kTilesK; ++tile, ++sequence)
        {
            int const stage = static_cast<int>(sequence % kStages);
            int const phase = static_cast<int>((sequence / kStages) & 1);
            Barrier::wait(&storage.loaded[stage], phase);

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

            // Keep one batch pending; each consumer WG releases its prior stage after retirement.
            if (tile > 0)
            {
                cute::warpgroup_wait<1>();
                if (threadIdx.x % 128 == 0)
                    Barrier::arrive(&storage.released[(sequence - 1) % kStages]);
            }
        }

        cute::warpgroup_wait<0>();
        if (threadIdx.x % 128 == 0)
            Barrier::arrive(&storage.released[(sequence - 1) % kStages]);

#pragma unroll
        for (int n_half = 0; n_half < 2; ++n_half)
        {
            int const local_n_begin = n_half * kNHalf;
            // GMMA's C register order places the two 64-column halves consecutively.
            constexpr int fragment_half = decltype(cute::size(accum))::value / 2;
#pragma unroll
            for (int i = n_half * fragment_half; i < (n_half + 1) * fragment_half; i += 2)
            {
                auto const coordinate = thread_identity(i);
                int const local_m = cute::get<0>(coordinate);
                int const local_n = cute::get<1>(coordinate);
                int const global_m = m_start + local_m;
                int const global_n = n_start + local_n;
                if (global_m < M)
                {
                    float const scale_a = SFA[global_m];
                    float2 const scale_b = make_float2(SFB[global_n], SFB[global_n + 1]);
                    float const value0 = (static_cast<float>(accum(i)) * scale_a) * scale_b.x;
                    float const value1 = (static_cast<float>(accum(i + 1)) * scale_a) * scale_b.y;
                    auto* destination = reinterpret_cast<__nv_bfloat162*>(storage.output
                        + swizzle_128_byte_offset(local_m, local_n));
                    *destination = __floats2bfloat162_rn(value0, value1);
                }
            }

            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            cutlass::arch::NamedBarrier::sync(kConsumerThreads, 0);
            if (threadIdx.x == 0)
            {
                cute::SM90_TMA_STORE_2D::copy(&c_map, storage.output,
                    n_start + local_n_begin, m_start);
                cute::tma_store_arrive();
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
            // The same 16 KiB buffer backs both N halves and may be overwritten after TMA reads it.
            cutlass::arch::NamedBarrier::sync(kConsumerThreads, 0);
        }
    }

    if (threadIdx.x == 0)
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    cutlass::arch::NamedBarrier::sync(kConsumerThreads, 0);
}

void check_cuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

} // namespace

void native_sm90_persistent_run(int m, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream)
{
    if (m <= 0 || a == nullptr || a_scale == nullptr || b == nullptr || b_scale == nullptr || output == nullptr)
        throw std::invalid_argument("native SM90 persistent GEMM requires positive M and non-null pointers");
    if ((reinterpret_cast<uintptr_t>(a) & 15) != 0 || (reinterpret_cast<uintptr_t>(b) & 15) != 0
        || (reinterpret_cast<uintptr_t>(output) & 15) != 0
        || (reinterpret_cast<uintptr_t>(a_scale) & (alignof(float) - 1)) != 0
        || (reinterpret_cast<uintptr_t>(b_scale) & (alignof(float) - 1)) != 0)
        throw std::invalid_argument("native SM90 persistent GEMM pointers do not meet tensor-map alignment");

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
        throw std::runtime_error("native SM90 persistent GEMM requires an SM90 GPU");

    constexpr size_t shared_bytes = sizeof(PersistentStorage);
    auto kernel = native_sm90_persistent_kernel;
    if (resources.active_blocks_per_sm == 0)
    {
        if (shared_bytes > static_cast<size_t>(properties.sharedMemPerBlockOptin))
            throw std::runtime_error("native SM90 persistent GEMM exceeds the device shared-memory limit");
        check_cuda(cudaFuncSetAttribute(kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared_bytes)));
        check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resources.active_blocks_per_sm, kernel,
            kThreads, shared_bytes));
        if (resources.active_blocks_per_sm == 0)
            throw std::runtime_error("native SM90 persistent GEMM cannot reside on the device");
    }

    uint64_t const m_tiles = (static_cast<uint64_t>(m) + kTileM - 1) / kTileM;
    uint64_t const total_jobs = static_cast<uint64_t>(m_tiles) * (kN / kTileN);
    int const blocks_per_sm = resources.active_blocks_per_sm < 2 ? resources.active_blocks_per_sm : 2;
    uint64_t const desired_blocks = static_cast<uint64_t>(properties.multiProcessorCount) * blocks_per_sm;
    unsigned int const grid_x = static_cast<unsigned int>(total_jobs < desired_blocks ? total_jobs : desired_blocks);
    if (grid_x == 0 || grid_x > static_cast<unsigned int>(properties.maxGridSize[0]))
        throw std::runtime_error("native SM90 persistent GEMM grid exceeds the device limit");

    auto const a_map = native_tensor_map<kK, kTileM, TmaTensor::A>(a, static_cast<uint64_t>(m));
    auto const b_map = native_tensor_map<kK, kTileN, TmaTensor::B>(b, kN);
    auto const c_map = native_tensor_map<kN, kTileM, TmaTensor::C>(output, static_cast<uint64_t>(m));
    auto const sfa = static_cast<float const*>(a_scale);
    auto const sfb = static_cast<float const*>(b_scale);
    native_sm90_persistent_kernel<<<dim3(grid_x), dim3(kThreads), shared_bytes, stream>>>(
        m, sfa, sfb, a_map, b_map, c_map);
    check_cuda(cudaGetLastError());
}

} // namespace deepseek_gemm::h100_experiment
