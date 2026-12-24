#include "native_sm90_pingpong.cuh"
#include "native_sm90_pingpong_device.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace deepseek_gemm::h100_experiment
{
namespace
{
using namespace native_sm90_pingpong_detail;

template <bool Clustered, bool FixedShape>
__global__ __launch_bounds__(kThreads, 1) void native_sm90_pingpong_kernel(int M, int N, int K,
    float const* SFA, float const* SFB, const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map, const __grid_constant__ CUtensorMap c_map)
{
    extern __shared__ __align__(1024) unsigned char dynamic_shared[];
    auto& storage = *reinterpret_cast<PingpongStorage<kStages>*>(dynamic_shared);
    native_sm90_pingpong_body<kStages, Clustered, FixedShape>(M, N, K, SFA, SFB, a_map, b_map, c_map, storage);
}

void check_cuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template <bool Clustered, bool FixedShape>
void launch_pingpong(int m, int n, int k, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream)
{
    if (m <= 0 || n < kTileN || k < kTileK || n % kTileN != 0 || k % kTileK != 0
        || k > std::numeric_limits<int32_t>::max() / (128 * 128)
        || a == nullptr || a_scale == nullptr || b == nullptr || b_scale == nullptr || output == nullptr)
        throw std::invalid_argument("native SM90 pingpong GEMM requires aligned positive N/K and non-null pointers");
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

    constexpr size_t shared_bytes = sizeof(PingpongStorage<kStages>);
    auto kernel = native_sm90_pingpong_kernel<Clustered, FixedShape>;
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
    uint64_t const n_tiles = static_cast<uint64_t>(n / kTileN);
    if ((m_tiles * n_tiles) % 4 != 0)
        throw std::invalid_argument("native SM90 pingpong GEMM requires output tiles divisible into cluster pairs");
    constexpr uint64_t cluster_m = Clustered ? 2 : 1;
    uint64_t const total_jobs = (m_tiles / cluster_m) * n_tiles;
    uint64_t const total_pairs = m_tiles * n_tiles / kConsumerGroups;
    uint64_t const sm_blocks = static_cast<uint64_t>(properties.multiProcessorCount)
        * resources.active_blocks_per_sm;
    uint64_t const desired_blocks = Clustered ? (sm_blocks & ~uint64_t(1)) : sm_blocks;
    uint64_t const grid_cap = Clustered && kGridStride ? total_jobs * cluster_m : total_pairs;
    unsigned int const grid_x = static_cast<unsigned int>(grid_cap < desired_blocks ? grid_cap : desired_blocks);
    if (grid_x == 0 || grid_x > static_cast<unsigned int>(properties.maxGridSize[0]))
        throw std::runtime_error("native SM90 pingpong GEMM grid exceeds the device limit");

    CUtensorMap a_map{};
    CUtensorMap b_map{};
    CUtensorMap c_map{};
    constexpr int b_rows_per_tile = Clustered && kUseCutlassPipeline && kFullBMulticast
        ? kTileN
        : (Clustered ? kTileN / 2 : kTileN);
    if constexpr (FixedShape)
    {
        a_map = native_tensor_map<4096, kTileM, TmaTensor::A>(a, static_cast<uint64_t>(m));
        b_map = native_tensor_map<4096, b_rows_per_tile, TmaTensor::B>(b, 4096);
#if defined(MYGEMM_NATIVE_PINGPONG_SMALL_EPILOGUE)
        c_map = native_tensor_map_runtime<64, TmaTensor::C, 32>(output, static_cast<uint64_t>(m), n);
#else
        c_map = native_tensor_map<4096, kTileM, TmaTensor::C>(output, static_cast<uint64_t>(m));
#endif
    }
    else
    {
        a_map = native_tensor_map_runtime<kTileM, TmaTensor::A>(a, static_cast<uint64_t>(m), k);
        b_map = native_tensor_map_runtime<b_rows_per_tile, TmaTensor::B>(
            b, static_cast<uint64_t>(n), k);
#if defined(MYGEMM_NATIVE_PINGPONG_SMALL_EPILOGUE)
        c_map = native_tensor_map_runtime<64, TmaTensor::C, 32>(output, static_cast<uint64_t>(m), n);
#else
        c_map = native_tensor_map_runtime<kTileM, TmaTensor::C>(output, static_cast<uint64_t>(m), n);
#endif
    }
    auto const sfa = static_cast<float const*>(a_scale);
    auto const sfb = static_cast<float const*>(b_scale);
    if constexpr (Clustered)
    {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {2, 1, 1};
        cudaLaunchConfig_t config{dim3(grid_x), dim3(kThreads), shared_bytes, stream, &attr, 1};
        check_cuda(cudaLaunchKernelEx(&config, kernel, m, n, k, sfa, sfb, a_map, b_map, c_map));
    }
    else
    {
        kernel<<<dim3(grid_x), dim3(kThreads), shared_bytes, stream>>>(m, n, k, sfa, sfb, a_map, b_map, c_map);
        check_cuda(cudaGetLastError());
    }
}

} // namespace

void native_sm90_pingpong_run(int m, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream)
{
#if defined(MYGEMM_NATIVE_PINGPONG_CLUSTER)
    if (native_sm90_pingpong_uses_cluster(m))
        return launch_pingpong<true, true>(m, 4096, 4096, a, a_scale, b, b_scale, output, stream);
#endif
    launch_pingpong<false, true>(m, 4096, 4096, a, a_scale, b, b_scale, output, stream);
}

void native_sm90_pingpong_run_shape(int m, int n, int k, void const* a, void const* a_scale,
    void const* b, void const* b_scale, void* output, cudaStream_t stream)
{
#if defined(MYGEMM_NATIVE_PINGPONG_SCALE)
    if (!native_sm90_pingpong_uses_cluster(m))
        throw std::invalid_argument("runtime-shape pingpong GEMM requires an even number of M tiles");
    launch_pingpong<true, false>(m, n, k, a, a_scale, b, b_scale, output, stream);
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
    throw std::runtime_error("runtime-shape pingpong GEMM requires MYGEMM_NATIVE_PINGPONG_SCALE");
#endif
}

} // namespace deepseek_gemm::h100_experiment
