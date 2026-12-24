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
#endif

#include <cuda_bf16.h>

#include <cstdint>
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

template <int TileM, int TileN, int TileK, int Stages, bool SeparateProducer, bool Multicast>
struct TmaSharedStorage
{
    alignas(128) int8_t a[TileM * TileK * Stages];
    alignas(128) int8_t b[TileN * TileK * Stages];
    alignas(8) uint64_t barriers[Stages];
    alignas(8) uint64_t released[SeparateProducer ? Stages : 1];
    alignas(8) uint64_t receivers[Multicast ? Stages : 1];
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
    bool SeparateProducer, bool TmaStore, bool Multicast, int TileK, int MGroup>
__global__ void native_sm90_int8_tma_kernel(int M, float const* SFA, float const* SFB, __nv_bfloat16* C,
    const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
    const __grid_constant__ OutputMap<TmaStore> c_map)
{
    extern __shared__ __align__(128) unsigned char dynamic_shared[];
    using LayoutA = TmaSmemLayout<TileM, TileK, Stages>;
    using LayoutB = TmaSmemLayout<TileN, TileK, Stages>;
    static_assert(TileM % 64 == 0 && kN % TileN == 0 && kK % TileK == 0);
    static_assert(Stages >= 2 && Stages <= kK / TileK);
    static_assert(cute::cosize_v<LayoutA> == TileM * TileK * Stages);
    static_assert(cute::cosize_v<LayoutB> == TileN * TileK * Stages);
    using Shared = TmaSharedStorage<TileM, TileN, TileK, Stages, SeparateProducer, Multicast>;
    auto& storage = *reinterpret_cast<Shared*>(dynamic_shared);
    auto sA = cute::make_tensor(cute::make_smem_ptr(storage.a), LayoutA{});
    auto sB = cute::make_tensor(cute::make_smem_ptr(storage.b), LayoutB{});

    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    constexpr int TilesK = kK / TileK;
    constexpr int ConsumerThreads = (TileM / 64) * kThreads;
    if (threadIdx.x == 0)
    {
        for (int stage = 0; stage < Stages; ++stage)
        {
            Barrier::init(&storage.barriers[stage], 1);
            if constexpr (SeparateProducer)
                Barrier::init(&storage.released[stage], TileM / 64);
            if constexpr (Multicast)
                Barrier::init(&storage.receivers[stage], 2);
        }
    }
    cutlass::arch::fence_barrier_init();
    if constexpr (Multicast)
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
        static_assert(!Multicast);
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
        native_tma_prefetch<TileM, TileN, TileK, Multicast>(a_map, b_map, storage.barriers[stage],
            storage.receivers[Multicast ? stage : 0], (tile / Stages) & 1,
            &sA(0, 0, stage), &sB(0, 0, stage), m_start, n_start, tile * TileK);
    };
    if constexpr (SeparateProducer)
    {
        if (threadIdx.x >= ConsumerThreads)
        {
            if (threadIdx.x == ConsumerThreads)
            {
                for (int tile = 0; tile < TilesK; ++tile)
                {
                    if (tile >= Stages)
                        Barrier::wait(&storage.released[tile % Stages], ((tile / Stages) - 1) & 1);
                    prefetch(tile);
                }
            }
            return;
        }
    }
    else if (threadIdx.x == 0)
    {
        constexpr int initial_tiles = Stages > 2 ? Stages : 1;
        for (int tile = 0; tile < initial_tiles; ++tile)
            prefetch(tile);
    }
    if constexpr (Stages == 2 && !SeparateProducer)
        Barrier::wait(&storage.barriers[0], 0);

    using Operation = std::conditional_t<TileN == 32, cute::SM90_64x32x32_S32S8S8_SS_TN,
        std::conditional_t<TileN == 64, cute::SM90_64x64x32_S32S8S8_SS_TN,
            std::conditional_t<TileN == 128, cute::SM90_64x128x32_S32S8S8_SS_TN,
                cute::SM90_64x256x32_S32S8S8_SS_TN>>>;
    using WarpgroupLayout = cute::Layout<cute::Shape<cute::Int<TileM / 64>, cute::_1, cute::_1>>;
    auto tiled_mma = cute::make_tiled_mma(cute::MMA_Atom<Operation>{}, WarpgroupLayout{});
    auto thread_mma = tiled_mma.get_slice(threadIdx.x);
    auto tCsA = thread_mma.partition_A(sA);
    auto tCsB = thread_mma.partition_B(sB);
    auto tCrA = thread_mma.make_fragment_A(tCsA);
    auto tCrB = thread_mma.make_fragment_B(tCsB);
    auto accum = cute::partition_fragment_C(tiled_mma,
        cute::make_shape(cute::Int<TileM>{}, cute::Int<TileN>{}));

#pragma unroll 1
    for (int tile = 0; tile < TilesK; ++tile)
    {
        int const current_stage = tile % Stages;
        int const current_phase = (tile / Stages) & 1;
        if constexpr (Stages > 2 || SeparateProducer)
            Barrier::wait(&storage.barriers[current_stage], current_phase);

        int const next_tile = tile + 1;
        if constexpr (Stages == 2 && !SeparateProducer)
        {
            if (next_tile < TilesK && threadIdx.x == 0)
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

        if constexpr (Stages == 2 && !SeparateProducer)
        {
            cute::warpgroup_wait<0>();
            if (next_tile < TilesK)
            {
                int const next_stage = next_tile % Stages;
                int const next_phase = (next_tile / Stages) & 1;
                Barrier::wait(&storage.barriers[next_stage], next_phase);
            }
        }
        else
        {
            if (tile > 0)
                cute::warpgroup_wait<1>();

            if constexpr (SeparateProducer)
            {
                // Each consumer warpgroup releases the stage after its WGMMA group retires.
                if (tile > 0 && threadIdx.x % kThreads == 0)
                    Barrier::arrive(&storage.released[(tile - 1) % Stages]);
            }
            else
            {
                if constexpr (TileM > 64)
                    __syncthreads(); // Both warpgroups must finish reading the stage being reused.
                int const prefetch_tile = tile + Stages - 1;
                if (tile > 0 && prefetch_tile < TilesK && threadIdx.x == 0)
                    prefetch(prefetch_tile);
            }
        }
    }
    if constexpr (Stages > 2 || SeparateProducer)
        cute::warpgroup_wait<0>();
    if constexpr (TmaStore)
    {
        static_assert(SeparateProducer && PackedStores && TileN % 64 == 0 && TileN * 2 <= Stages * TileK);
        // The consumers can reuse A's shared storage once both warpgroups have drained.
        cutlass::arch::NamedBarrier::sync(ConsumerThreads, 0);
    }

    auto identity = cute::make_identity_tensor(
        cute::make_shape(cute::Int<TileM>{}, cute::Int<TileN>{}));
    auto thread_identity = thread_mma.partition_C(identity);
    for (int i = 0; i < cute::size(accum); i += PackedStores ? 2 : 1)
    {
        auto const coordinate = thread_identity(i);
        int const local_m = cute::get<0>(coordinate);
        int const local_n = cute::get<1>(coordinate);
        int const global_m = m_start + local_m;
        int const global_n = n_start + local_n;
        if (global_m < M && global_n < kN)
        {
            float const scale_a = SFA[global_m];
            auto* output = C + size_t(global_m) * kN + global_n;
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
                float2 const scale_b = MGroup > 0 ? *reinterpret_cast<float2 const*>(SFB + global_n)
                                                 : make_float2(SFB[global_n], SFB[global_n + 1]);
                float const value0 = (static_cast<float>(accum(i)) * scale_a) * scale_b.x;
                float const value1 = (static_cast<float>(accum(i + 1)) * scale_a) * scale_b.y;
                *reinterpret_cast<__nv_bfloat162*>(output) = __floats2bfloat162_rn(value0, value1);
            }
            else
            {
                *output = __float2bfloat16_rn((static_cast<float>(accum(i)) * scale_a) * SFB[global_n]);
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
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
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
#endif
}

#if defined(MYGEMM_NATIVE_TMA)
namespace
{
template <int TileM, int TileN, int Stages, bool PackedStores, bool SeparateProducer = false,
    bool TmaStore = false, bool Multicast = false, int TileK = kTileK, int MGroup = 0>
void launch_tma(int m, void const* a, void const* a_scale, void const* b, void const* b_scale,
    void* output, cudaStream_t stream)
{
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));

    constexpr size_t shared_bytes = sizeof(TmaSharedStorage<TileM, TileN, TileK, Stages, SeparateProducer, Multicast>);
    auto kernel = native_sm90_int8_tma_kernel<TileM, TileN, Stages, PackedStores, SeparateProducer, TmaStore, Multicast,
        TileK, MGroup>;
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

    auto const a_map = native_tensor_map<kK, TileM, TmaTensor::A>(a, static_cast<uint64_t>(m));
    auto const b_map = native_tensor_map<kK, TileN, TmaTensor::B>(b, kN);
    OutputMap<TmaStore> c_map{};
    if constexpr (TmaStore)
        c_map = native_tensor_map<kN, TileM, TmaTensor::C>(output, static_cast<uint64_t>(m));
    dim3 const grid((static_cast<unsigned int>(m) + TileM - 1) / TileM, kN / TileN);
    constexpr int threads = (TileM / 64) * kThreads + (SeparateProducer ? 32 : 0);
    auto const sfa = static_cast<float const*>(a_scale);
    auto const sfb = static_cast<float const*>(b_scale);
    auto c = static_cast<__nv_bfloat16*>(output);
    if constexpr (Multicast)
    {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {2, 1, 1};
        cudaLaunchConfig_t config{grid, dim3(threads), shared_bytes, stream, &attribute, 1};
        status = cudaLaunchKernelEx(&config, kernel, m, sfa, sfb, c, a_map, b_map, c_map);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    }
    else
    {
        kernel<<<grid, threads, shared_bytes, stream>>>(m, sfa, sfb, c, a_map, b_map, c_map);
    }
}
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
            return {"native_sm90_128x128x128_tma_wgmma_pingpong6_2wg_tma_store2_mc2_async_pipeline",
                native_sm90_pingpong_run};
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
}
