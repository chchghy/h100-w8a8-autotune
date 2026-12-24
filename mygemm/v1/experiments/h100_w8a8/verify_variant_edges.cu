#include "int8_gemm.cuh"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace deepseek_gemm::mygemm;

static void check_cuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T>
class DeviceBuffer
{
public:
    explicit DeviceBuffer(size_t size) { check_cuda(cudaMalloc(&data, size * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(DeviceBuffer const&) = delete;
    DeviceBuffer& operator=(DeviceBuffer const&) = delete;
    T* data = nullptr;
};

template <uint32_t N_BLOCK, uint32_t N_WARP, uint32_t SPLITS, uint32_t SLICES, uint32_t M_WARP = 8>
static void verify(int n, int k, size_t input_offset = 0)
{
    constexpr int m = 3;
    using Args = PER_CHANNEL_GEMM_K_ARGS<SPLITS, SLICES, true, 128>;
    auto config = Dispatcher::Config::create<M_WARP, N_BLOCK, M_WARP, N_WARP, 1, 0, Args>();
    DeviceBuffer<int8_t> a(size_t(m) * k + input_offset), b(size_t(n) * k + input_offset);
    DeviceBuffer<float> sa(m), sb(n);
    DeviceBuffer<__nv_bfloat16> output(size_t(m) * n);
    DeviceBuffer<uint8_t> workspace(std::max(size_t(128), config.total_workspace_bytes(m, n, k)));
    std::vector<float> scale_a{0.125f, 0.25f, 0.5f};
    std::vector<float> scale_b(n);
    for (int col = 0; col < n; ++col)
        scale_b[col] = 0.0625f * (1u << (col % 4));
    check_cuda(cudaMemset(a.data + input_offset, 0x80, size_t(m) * k));
    check_cuda(cudaMemset(b.data + input_offset, 0x80, size_t(n) * k));
    check_cuda(cudaMemcpy(sa.data, scale_a.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(sb.data, scale_b.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    int8_gemm_perchannel_quant<M_WARP, N_BLOCK, M_WARP, N_WARP, 1, 0, Args>(
        workspace.data, a.data + input_offset, sa.data, b.data + input_offset, sb.data,
        output.data, m, n, k, nullptr);
    check_cuda(cudaGetLastError());
    std::vector<__nv_bfloat16> result(size_t(m) * n);
    check_cuda(cudaMemcpy(result.data(), output.data, result.size() * sizeof(result[0]), cudaMemcpyDeviceToHost));
    for (int row = 0; row < m; ++row)
        for (int col = 0; col < n; ++col)
        {
            float expected = __bfloat162float(__float2bfloat16_rn((16384.0f * k * scale_a[row]) * scale_b[col]));
            if (__bfloat162float(result[row * n + col]) != expected)
                throw std::runtime_error("incorrect BF16 output for edge case");
        }
    std::printf("verified N=%d K=%d split=%u slice=%u warp_m=%u input_offset=%zu\n",
        n, k, SPLITS, SLICES, M_WARP, input_offset);
}

int main()
{
    verify<8, 8, 1, 1>(12, 131068);
    verify<8, 8, 1, 1>(12, 131072);
    verify<64, 16, 1, 1>(68, 260);
    verify<64, 16, 2, 1>(68, 260);
    verify<64, 16, 1, 2>(68, 260);
    verify<64, 16, 1, 1, 16>(68, 272);
    verify<64, 16, 1, 1, 16>(68, 272, 1);
    verify<64, 16, 2, 1, 16>(68, 272);
    verify<64, 16, 1, 2, 16>(68, 272);
    verify<8, 8, 1, 1, 16>(12, 131072);
}
