#include "benchmark_helper.h"
#include "int8_gemm.h"
#include "test.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <sys/types.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <unordered_set>
#include <vector>

using namespace deepseek_gemm::mygemm;

int max_m = 8192;
float best_gemm_cost_us = -1;

cudaError_t bf162fp32_convert(void* d_in, void* d_out, int num_elements, cudaStream_t stream);

template <typename T>
void print_matrix(char const* name, T const* matrix, int rows, int cols, int show_rows = 8, int show_cols = 20)
{
    printf("%s (showing %dx%d):\n", name, show_rows, show_cols);
    for (int i = 0; i < std::min(show_rows, rows); i++)
    {
        for (int j = 0; j < std::min(show_cols, cols); j++)
        {
            printf("%.6f ", float(matrix[i * cols + j]));
        }
        printf("\n");
    }
}

void init_int8_matrix(int8_t* matrix, int rows, int cols)
{
    for (int i = 0; i < rows; ++i)
    {
        for (int j = 0; j < cols; ++j)
        {
            matrix[i * cols + j] = rand() % 256 - 128;
        }
    }
}

void init_fp32_matrix(float* matrix, int rows, int cols)
{
    for (int i = 0; i < rows * cols; i++)
    {
        matrix[i] = rand() % 10000 / 1000000.0;
    }
}

void print_qmatrix(char const* name, int8_t* matrix, int rows, int cols, int show_rows, int show_cols)
{
    printf("%s (showing %dx%d):\n", name, show_rows, show_cols);
    for (int i = 0; i < std::min(show_rows, rows); i++)
    {
        for (int j = 0; j < std::min(show_cols, cols); j++)
        {
            printf("%6.1d ", matrix[i * cols + j]);
        }
        printf("\n");
    }
}

void check(Dispatcher::Config const& config, float* h_C, float* h_C_ref, int M, int N, int K)
{
    float max_error = 0.0f;
    // 打印部分结果
    // print_qmatrix("Matrix A (int8)", (int8_t *)h_A.data(), M, K);
    // print_qmatrix("Matrix B (int8)", (int8_t *)h_B.data(), N, K);
    // print_matrix("GPU Result (fp32)", h_C, M, N);
    // print_matrix("CPU Reference (fp32)", h_C_ref, M, N);

    // 验证结果
    int first_idx = 0;
    int err_idx = 0;
    bool finite = true;
    for (int i = 0; i < M * N; ++i)
    {
        if (!std::isfinite(h_C[i]) || !std::isfinite(h_C_ref[i]))
        {
            first_idx = err_idx = i;
            finite = false;
            break;
        }
        if (fabsf(h_C[i]) < 1e-3 && fabsf(h_C_ref[i]) < 1e-3)
            continue;
        float tmp_error = fabsf(h_C[i] - h_C_ref[i]) / std::max(fabsf(h_C_ref[i]), 1e-3f);
        if (tmp_error > 1e-2 && first_idx == 0)
            first_idx = i;
        if (tmp_error > max_error)
            err_idx = i;
        max_error = fmaxf(max_error, tmp_error);
    }
    if (finite && max_error < 5e-2)
    {
        printf("Results verified successfully, M = %d, N = %d, K = %d, config = %s, max_error=%.8f\n", M, N, K,
            config.to_string(true).c_str(), max_error);
    }
    else
    {
        printf("id (%d, %d) has first error: exp %.4f but get %.4f, config = %s\n", first_idx / N, first_idx % N,
            h_C_ref[first_idx], h_C[first_idx], config.to_string(true).c_str());
        printf("id (%d, %d) has max absolute error: exp %.4f but get %.4f maxError:%.4f\n", err_idx / N, err_idx % N,
            h_C_ref[err_idx], h_C[err_idx], max_error);
        printf("Results verification failed, M = %d, N = %d, K = %d, config = %s\n", M, N, K,
            config.to_string(true).c_str());
        std::exit(EXIT_FAILURE);
    }
}

// ============================================================================
// Per-channel CPU reference
// C[m,n] = A_scales[m] * B_scales[n] * sum_k( A[m,k] * B[n,k] )
// ============================================================================
void cpu_per_channel_gemm(int8_t const* a_base, float const* a_scales_base,
    int8_t const* b_base, float const* b_scales_base,
    float* c_base, int M, int N, int K)
{
    for (int m = 0; m < M; ++m)
    {
        for (int n = 0; n < N; ++n)
        {
            float sum = 0.0f;
            int64_t sum_ = 0;
            for (int k = 0; k < K; ++k)
            {
                int const a_idx = m * K + k;
                int const b_idx = n * K + k;
                sum_ += a_base[a_idx] * b_base[b_idx];
            }
            sum = (float) (sum_) * a_scales_base[m] * b_scales_base[n];
            c_base[m * N + n] = sum;
        }
    }
}

// Function to run benchmark tests
static std::pair<float, std::string> run_benchmark_test(
    Dispatcher::Config const& config, Dispatcher::GEMM const& gemm,
    int M, int N, int K, void* d_workspace, int8_t* d_A, float* d_AS, int8_t* d_B, float* d_BS,
    uint16_t* d_C1, float* d_C2)
{
    static bool init_flag = false;
    static BenchmarkHelper benchmark_helper;
    if (!init_flag)
    {
        init_flag = true;
        benchmark_helper.Initialize();
    }
    int32_t warm_up = 5;
    int32_t iter = 20;

    // Benchmark Dispatch
    bool error_flag = false;
    auto dispatch_func = [&](cudaStream_t stream)
    {
        gemm(d_workspace, d_A, d_AS, d_B, d_BS, d_C1, M, N, K, stream);

        if (auto err = cudaGetLastError(); err != cudaSuccess)
        {
            printf("Config = %s, error in gemm: %s\n", config.to_string().c_str(), cudaGetErrorString(err));
            error_flag = true;
        }
    };

    auto dispatch_cost_us = -1.0f;
    int32_t actual_case_count = 1;
    dispatch_cost_us += (double) benchmark_helper.Benchmark(dispatch_func, warm_up, iter);
    dispatch_cost_us /= actual_case_count;

    #if 0
        // Future group GEMM replacement, aligned with int8_gemm.  It requires
        // group, m_expert_case_count, generator and d_cumsum to be added to mygemm.
        auto group_dispatch_cost_us = -1.0f;
        int32_t actual_m_expert_case_count = 0;
        for (int i = 0; i < ((group > 1) ? m_expert_case_count : 1); ++i)
        {
            if (group > 1)
            {
                auto [h_cumsum, active_group_count] = generator->generate(M, group);
                CHECK_CUDA_RESULT(cudaMemcpy(d_cumsum, h_cumsum.data(), (group + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
            group_dispatch_cost_us += (double) benchmark_helper.Benchmark(dispatch_func, warm_up, iter);
            actual_m_expert_case_count = i + 1;
            if (best_gemm_cost_us > 0)
            {
                constexpr int32_t limit = 5;
                if (actual_m_expert_case_count - limit >= 1
                    && group_dispatch_cost_us / actual_m_expert_case_count > best_gemm_cost_us * 1.5)
                    break;
                if (actual_m_expert_case_count - limit >= 4
                    && group_dispatch_cost_us / actual_m_expert_case_count > best_gemm_cost_us * 1.2)
                    break;
                if (actual_m_expert_case_count - limit >= 8
                    && group_dispatch_cost_us / actual_m_expert_case_count > best_gemm_cost_us * 1.1)
                    break;
                if (actual_m_expert_case_count - limit >= 12
                    && group_dispatch_cost_us / actual_m_expert_case_count > best_gemm_cost_us * 1.05)
                    break;
                if (actual_m_expert_case_count - limit >= 16
                    && group_dispatch_cost_us / actual_m_expert_case_count > best_gemm_cost_us * 1.01)
                    break;
                if (actual_m_expert_case_count - limit >= 48
                    && group_dispatch_cost_us / actual_m_expert_case_count >= best_gemm_cost_us)
                    break;
            }
        }
        group_dispatch_cost_us /= actual_m_expert_case_count;
    #endif
    
    double dispatch_flops = 2.0 * M * N * K;                                      // FMA operations
    double dispatch_tflops = dispatch_flops / dispatch_cost_us / 1000.0 / 1000.0; // TFLOPS

    // Calculate bandwidth for per-channel dispatch
    // Read: M*K*1 (matrix A, int8) + M*1*4 (A scales, float) + N*K*1 (matrix B, int8) + N*1*4 (B scales, float)
    // Write: M*N*2 (matrix C, bf16)
    double bytes_read = M * K * sizeof(int8_t) + M * sizeof(float)
        + N * K * sizeof(int8_t) + N * sizeof(float);
    double bytes_write = M * N * sizeof(uint16_t);
    double total_bytes = bytes_read + bytes_write;
    double bandwidth_gb_s = total_bytes / dispatch_cost_us / 1000.0; // GB/s

    std::string summary;
    summary.resize(4096);
    if (!error_flag)
    {
        snprintf(&summary[0], summary.size(),
            "INT8 Dispatch: Config=%s, M=%d, N=%d, K=%d, time: %.3f us, "
            "performance: %.2f TFLOPS, bandwidth: %.2f GB/s, case_count=%d\n",
            config.to_string().c_str(), M, N, K, dispatch_cost_us, dispatch_tflops,
            bandwidth_gb_s, actual_case_count);
        return {dispatch_cost_us, summary};
    }
    else
    {
        return {-1, summary};
    }
}

// Combined function for accuracy testing and benchmarking
static std::pair<float, std::string> run_quant_test(
    Dispatcher::Config const& config, Dispatcher::GEMM const& gemm,
    int M, int N, int K,
    bool check_flag = false, bool benchmark_flag = false, bool dump_summary = true)
{
    // Allocate host memory
    static std::vector<int8_t> h_A(max_m * K);
    static std::vector<int8_t> h_B(N * K);
    static std::vector<float> h_AS(max_m);
    static std::vector<float> h_BS(N);
    static std::vector<float> h_C(max_m * N, 0.0f);
    static std::vector<float> h_C_ref(max_m * N, 0.0f);
    static std::vector<uint16_t> h_C_zero(max_m * N, 0);

    // Allocate device memory
    static size_t workspace_bytes = Dispatcher::MAX_WORKSPACE_BYTES;
    static int8_t *d_A, *d_B;
    static float *d_AS, *d_BS;
    static uint16_t* d_C1;
    static float* d_C2;
    static void* d_workspace;

    static bool init_flag = false;
    if (!init_flag)
    {
        // Initialize matrices
        init_int8_matrix(h_A.data(), max_m, K);
        init_int8_matrix(h_B.data(), N, K);
        init_fp32_matrix(h_AS.data(), max_m, 1);
        init_fp32_matrix(h_BS.data(), N, 1);

        void* d_base = nullptr;
        auto ceil = [](size_t val) -> size_t { return (val + 1023) & ~(size_t) 1023; };
        const size_t total_bytes = ceil(size_t(max_m) * K) + ceil(size_t(max_m) * sizeof(float))
            + ceil(size_t(N) * K) + ceil(size_t(N) * sizeof(float))
            + ceil(size_t(max_m) * N * sizeof(uint16_t)) + ceil(size_t(max_m) * N * sizeof(float))
            + ceil(Dispatcher::MAX_WORKSPACE_BYTES);
        if (auto err = cudaMalloc(&d_base, total_bytes); err != cudaSuccess)
        {
            fprintf(stderr, "Error in cudaMalloc: %s, config = %s\n", cudaGetErrorString(err), config.to_string().c_str());
            std::exit(EXIT_FAILURE);
        }
        char* addr = (char*) d_base;
        size_t offset = 0;

        d_A = (int8_t*) (addr + offset);
        offset += ceil(max_m * K * sizeof(int8_t));

        d_AS = (float*) (addr + offset);
        offset += ceil(max_m * sizeof(float));

        d_B = (int8_t*) (addr + offset);
        offset += ceil(N * K * sizeof(int8_t));

        d_BS = (float*) (addr + offset);
        offset += ceil(N * sizeof(float));

        d_C1 = (uint16_t*) (addr + offset);
        offset += ceil(max_m * N * sizeof(uint16_t));

        d_C2 = (float*) (addr + offset);
        offset += ceil(max_m * N * sizeof(float));

        d_workspace = (void*) (addr + offset);
        offset += ceil(Dispatcher::MAX_WORKSPACE_BYTES);

        if (offset > total_bytes)
        {
            printf("total_bytes is too small, total_bytes = %zu, offset = %zu\n", total_bytes, offset);
            exit(-1);
        }

        CHECK_CUDA_RESULT(cudaMemcpy(d_A, h_A.data(), max_m * K * sizeof(int8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_RESULT(cudaMemcpy(d_AS, h_AS.data(), max_m * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_RESULT(cudaMemcpy(d_B, h_B.data(), N * K * sizeof(int8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_RESULT(cudaMemcpy(d_BS, h_BS.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_RESULT(cudaMemcpy(d_C1, h_C_zero.data(), max_m * N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    int num = M * N;

    if (check_flag)
    {
        // CPU reference calculation
        static bool init_h_C_ref_flag = false;
        if (!init_h_C_ref_flag)
        {
            cpu_per_channel_gemm(
                h_A.data(), h_AS.data(), h_B.data(), h_BS.data(), h_C_ref.data(), max_m, N, K);
            init_h_C_ref_flag = true;
        }

        if (auto err = cudaGetLastError(); err != cudaSuccess)
        {
            printf(
                "Error in gemm, 0: %s, config = %s\n", cudaGetErrorString(err), config.to_string().c_str());
            return {-1.0, ""};
        }
        CHECK_CUDA_RESULT(cudaMemcpy(d_C1, h_C_zero.data(), M * N * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (auto err = cudaGetLastError(); err != cudaSuccess)
        {
            printf(
                "Failed to reset d_C1 to zero: %s, config = %s\n", cudaGetErrorString(err), config.to_string().c_str());
            return {-1.0, ""};
        }

        gemm(d_workspace, d_A, d_AS, d_B, d_BS, d_C1, M, N, K, nullptr);
        if (auto err = cudaGetLastError(); err != cudaSuccess)
        {
            printf("Error in gemm: %s, config = %s\n", cudaGetErrorString(err), config.to_string().c_str());
            return {-1.0, ""};
        }
        CHECK_CUDA_RESULT(bf162fp32_convert(d_C1, d_C2, num, nullptr));
        if (auto err = cudaGetLastError(); err != cudaSuccess)
        {
            printf("Error in bf162fp32_convert: %s\n", cudaGetErrorString(err));
            return {-1.0, ""};
        }

        // Copy results from device to host
        CHECK_CUDA_RESULT(cudaMemcpy(h_C.data(), d_C2, M * N * sizeof(float), cudaMemcpyDeviceToHost));

        check(config, h_C.data(), h_C_ref.data(), M, N, K);
    }

    init_flag = true;

    if (benchmark_flag)
    {
        auto [cost, summary] = run_benchmark_test(
            config, gemm, M, N, K, d_workspace, d_A, d_AS, d_B, d_BS, d_C1, d_C2);
        if (dump_summary)
        {
            printf("%s\n", summary.c_str());
        }
        return {cost, summary};
    }
    return {-1.0f, std::string()};
}

void test_fallback_gemm(uint32_t m, uint32_t n, uint32_t k,
    bool check_fallback_flag, bool benchmark_fallback_flag)
{
    auto [fallback_gemm, fallback_config]
        = Dispatcher::Instance().get_fallback_gemm(m, n, k);
    if (fallback_gemm != nullptr)
    {
        printf("FALLBACK_GEMM, M = %d, N = %d, K = %d, config = %s\n", m, n, k,
            fallback_config.to_string().c_str());
        run_quant_test(fallback_config, fallback_gemm, m, n, k, check_fallback_flag, benchmark_fallback_flag);
    }
    else
    {
        printf("No fallback gemm found for M = %d, N = %d, K = %d\n", m, n, k);
    }

    auto [best_gemm, best_config] = Dispatcher::Instance().get_best_gemm(m, n, k);
    if (best_gemm != nullptr)
    {
        printf("BEST_GEMM, M = %d, N = %d, K = %d, config = %s\n", m, n, k,
            best_config.to_string().c_str());
        run_quant_test(best_config, best_gemm, m, n, k, check_fallback_flag, benchmark_fallback_flag);
    }
    else
    {
        printf("No best gemm found for M = %d, N = %d, K = %d\n", m, n, k);
    }
}

bool int8_gemm_filter(Dispatcher::Config const& config, uint32_t m, uint32_t n, uint32_t k)
{
    bool f4 = false;
    if (m <= 8)
    {
        f4 = (config.m_per_block == 8);
    }
    else if (m <= 16)
    {
        f4 = (8 <= config.m_per_block && config.m_per_block <= 16);
    }
    else if (m <= 24)
    {
        f4 = (16 <= config.m_per_block && config.m_per_block <= 24);
    }
    else if (m <= 32)
    {
        f4 = (24 <= config.m_per_block && config.m_per_block <= 32);
    }
    else if (m <= 48)
    {
        f4 = (32 <= config.m_per_block && config.m_per_block <= 48);
    }
    else if (m <= 80)
    {
        f4 = (32 <= config.m_per_block && config.m_per_block <= 64);
    }
    else if (m <= 96)
    {
        f4 = (32 <= config.m_per_block && config.m_per_block <= 96);
    }
    else
    {
        f4 = (48 <= config.m_per_block);
    }
    return !f4;
}

float get_benchmark_truncate_coe(uint32_t t)
{
    if (t <= 512)
    {
        return 4.0f;
    }
    if (t <= 1024)
    {
        return 2.0f;
    }
    return 1.5f;
}

int main(int argc, char* argv[])
{
    setbuf(stdout, NULL);
    bool benchmark_flag = false;
    bool check_flag = false;
    bool check_best_gemm_flag = false;
    bool check_best_gemm_loop_flag = false;
    bool benchmark_fallback_flag = false;
    bool check_fallback_flag = false;

    if (argc < 5 || argc > 6)
    {
        printf("./test_per_channel_gemm flag n k topk [m0,m1,...] but got %d args\n", argc);
        return -1;
    }

    std::string arg = argv[1];
    if (arg == "1")
    {
        benchmark_flag = true;
    }
    if (arg == "2")
    {
        check_flag = true;
    }
    if (arg == "3")
    {
        benchmark_flag = true;
        check_flag = true;
    }
    if (arg == "4")
    {
        benchmark_flag = true;
        check_best_gemm_flag = true;
    }
    if (arg == "5")
    {
        benchmark_flag = true;
        check_best_gemm_loop_flag = true;
    }
    if (arg == "6")
    {
        benchmark_fallback_flag = true;
    }
    if (arg == "7")
    {
        check_fallback_flag = true;
    }

    if (arg.size() != 1 || arg[0] < '1' || arg[0] > '7')
        return 1;
    int n = atoi(argv[2]);
    int k = atoi(argv[3]);
    size_t topk = (size_t) atoi(argv[4]);

    std::vector<int> t_list = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 28, 32, 36, 40, 44,
        48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120, 124, 128, 256, 384, 512, 640,
        768, 896, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192};

    if (argc == 6)
    {
        std::stringstream values(argv[5]);
        std::string value;
        t_list.clear();
        while (std::getline(values, value, ','))
        {
            size_t end;
            const int m = std::stoi(value, &end);
            if (end != value.size() || m <= 0 || m > 8192)
                return 1;
            t_list.push_back(m);
        }
        if (t_list.empty())
            return 1;
        std::sort(t_list.begin(), t_list.end());
        t_list.erase(std::unique(t_list.begin(), t_list.end()), t_list.end());
    }
    if (n <= 0 || k <= 0 || atoi(argv[4]) < 0 ||
        (topk == 0 && !benchmark_fallback_flag && !check_fallback_flag))
        return 1;
    max_m = t_list.back();
    if (n > std::numeric_limits<int>::max() / max_m ||
        k > std::numeric_limits<int>::max() / std::max(max_m, n))
        return 1;

    std::set<uint32_t> m_per_block_set;

    using VECTOR_T = std::pair<Dispatcher::Config, Dispatcher::GEMM>;
    std::vector<VECTOR_T> all_gemms;
    for (auto const& pr : Dispatcher::Instance().gemms())
    {
        all_gemms.emplace_back(pr);
        m_per_block_set.insert(pr.first.m_per_block);
    }
    std::sort(all_gemms.begin(), all_gemms.end(),
        [&](VECTOR_T const& lhs, VECTOR_T const& rhs) -> bool
        {
            auto hash = Dispatcher::Hash<Dispatcher::Config>();
            return hash(lhs.first) < hash(rhs.first);
        });

    if (all_gemms.empty())
    {
        printf("not found gemms\n");
        return 0;
    }

    uint32_t min_opt_m_per_block = *m_per_block_set.begin(), max_opt_m_per_block = *m_per_block_set.begin();
    std::unordered_set<std::string> topk_gemm_conf;

    struct LoopTimer
    {
        int m;
        int n;
        int k;
        size_t gemm_count;
        int min_opt_m_per_block;
        int max_opt_m_per_block;
        std::chrono::steady_clock::time_point start;

        LoopTimer(int m_, int n_, int k_, size_t gemm_count_, int min_opt_m_per_block_,
            int max_opt_m_per_block_)
            : m(m_)
            , n(n_)
            , k(k_)
            , gemm_count(gemm_count_)
            , min_opt_m_per_block(min_opt_m_per_block_)
            , max_opt_m_per_block(max_opt_m_per_block_)
            , start(std::chrono::steady_clock::now())
        {
        }
        ~LoopTimer()
        {
            auto end = std::chrono::steady_clock::now();
            double elapsed_s = std::chrono::duration<double>(end - start).count();
            printf(
                "[INFO] m=%d, n=%d, k=%d, gemm_count=%zu, m_per_block=[%d, %d], elapsed=%.3f "
                "s\n",
                m, n, k, gemm_count, min_opt_m_per_block, max_opt_m_per_block, elapsed_s);
        }
    };

    auto prev_m = 1;
    std::unordered_map<std::string, uint32_t> gemm_test_count;
    std::unordered_map<std::string, uint32_t> gemm_accept_count;
    for (auto t : t_list)
    {
        auto m = t;

        if (check_fallback_flag || benchmark_fallback_flag)
        {
            test_fallback_gemm(m, n, k, check_fallback_flag, benchmark_fallback_flag);
            continue;
        }

        auto upper_tile = m_per_block_set.lower_bound(m * 1.5);
        max_opt_m_per_block = std::max(max_opt_m_per_block,
            upper_tile == m_per_block_set.end() ? *m_per_block_set.rbegin() : *upper_tile);

        decltype(all_gemms) gemms;
        for (auto const& pr : all_gemms)
        {
            bool need_test = false;
            bool f1 = false, f2 = false, f3 = false, f4 = false, f5 = false;
            // white list
            if (min_opt_m_per_block <= pr.first.m_per_block && pr.first.m_per_block <= max_opt_m_per_block)
            {
                need_test = true;
                f1 = true;
            }
            if (topk_gemm_conf.count(pr.first.to_string()))
            {
                need_test = true;
                f2 = true;
            }
            // black list
            if (benchmark_flag && pr.first.m_per_block < max_opt_m_per_block && gemm_test_count[pr.first.to_string()]
                && gemm_accept_count[pr.first.to_string()] == 0)
            {
                need_test = false;
                f3 = true;
            }
            if (benchmark_flag && pr.first.m_per_block == max_opt_m_per_block && m <= 80
                && gemm_test_count[pr.first.to_string()] >= 4 && gemm_accept_count[pr.first.to_string()] == 0)
            {
                need_test = false;
                f4 = true;
            }
            if (benchmark_flag && pr.first.m_per_block == max_opt_m_per_block && m > 80 && m <= 256
                && gemm_test_count[pr.first.to_string()] >= 8 && gemm_accept_count[pr.first.to_string()] == 0)
            {
                need_test = false;
                f4 = true;
            }
            if (benchmark_flag && pr.first.m_per_block == max_opt_m_per_block && m > 256 && m <= 1024
                && gemm_test_count[pr.first.to_string()] >= 12 && gemm_accept_count[pr.first.to_string()] == 0)
            {
                need_test = false;
                f4 = true;
            }
            if (benchmark_flag && pr.first.m_per_block == max_opt_m_per_block && m > 1024
                && gemm_test_count[pr.first.to_string()] >= 16 && gemm_accept_count[pr.first.to_string()] == 0)
            {
                need_test = false;
                f4 = true;
            }
            if (int8_gemm_filter(pr.first, m, n, k))
            {
                need_test = false;
                f5 = true;
            }
            if (need_test && pr.first.is_ok(m, n, k, nullptr))
            {
                gemms.emplace_back(pr);
            }
            // printf(
            //     "DEBUG, M=%d, N=%d, K=%d, need_test=%d, flag=%d,%d,%d,%d,%d, is_ok=%d, config=%s\n",
            //     m, n, k, need_test, f1, f2, f3, f4, f5,
            //     pr.first.is_ok(m, n, k, nullptr), pr.first.to_string().c_str());
        }

        LoopTimer loop_timer(m, n, k, gemms.size(), min_opt_m_per_block, max_opt_m_per_block);
        VECTOR_T best_gemm;
        using RESULT_T = std::tuple<float, std::string, VECTOR_T>;
        std::vector<RESULT_T> benchmark_result;
        auto result_cmp = [](const RESULT_T& lhs, const RESULT_T& rhs) { return std::get<0>(lhs) < std::get<0>(rhs); };

        best_gemm_cost_us = best_gemm_cost_us * m * 1.1 / prev_m;

        for (auto const& pr : std::vector<VECTOR_T>(gemms.begin(), gemms.end()))
        {
            auto [gemm_cost_us, summary]
                = run_quant_test(pr.first, pr.second, m, n, k, check_flag, benchmark_flag, false);
            if (gemm_cost_us > 0)
            {
                benchmark_result.emplace_back(std::make_tuple(gemm_cost_us, summary, pr));
                if (!best_gemm.second || best_gemm_cost_us > gemm_cost_us)
                {
                    best_gemm_cost_us = gemm_cost_us;
                    best_gemm = pr;
                }
            }
            gemm_test_count[pr.first.to_string()]++;
        }

        if (benchmark_result.size())
        {
            std::sort(benchmark_result.begin(), benchmark_result.end(), result_cmp);
            // for (auto const& [tmp0, summary, tmp1] : benchmark_result)
            // {
            //     printf("DEBUG, ALL, SORTED, %s", summary.c_str());
            // }
            if (topk < benchmark_result.size())
            {
                benchmark_result.resize(topk);
            }
            for (size_t i = 1; i < benchmark_result.size(); ++i)
            {
                float coe = get_benchmark_truncate_coe(t);
                if (std::get<0>(benchmark_result[0]) * coe < std::get<0>(benchmark_result[i]))
                {
                    benchmark_result.resize(i);
                }
            }
            topk_gemm_conf.clear();
            for (auto const& [cost, summary, pr] : benchmark_result)
            {
                topk_gemm_conf.insert(pr.first.to_string());
                gemm_accept_count[pr.first.to_string()]++;
            }
            min_opt_m_per_block = std::get<2>(benchmark_result[0]).first.m_per_block;
            if (auto iter = m_per_block_set.upper_bound(min_opt_m_per_block); iter != m_per_block_set.end())
            {
                max_opt_m_per_block = std::max(max_opt_m_per_block, *iter);
            }
            else
            {
                max_opt_m_per_block = std::max(max_opt_m_per_block, min_opt_m_per_block);
            }
            for (auto const& [tmp0, summary, tmp1] : benchmark_result)
            {
                printf("%s", summary.c_str());
            }
        }
        else
        {
            printf("No candidate GEMM configs for M = %d, N = %d, K = %d. registered_m_per_block = [", m, n, k);
            bool first = true;
            for (auto m_per_block : m_per_block_set)
            {
                printf("%s%u", first ? "" : ", ", m_per_block);
                first = false;
            }
            printf("], selected_m_per_block_range = [%u, %u], all_gemms = %zu\n",
                min_opt_m_per_block, max_opt_m_per_block, all_gemms.size());
        }
        if (best_gemm_cost_us > 0 && best_gemm.second)
        {
            printf("BEST_GEMM, M = %d, N = %d, K = %d, cost_us = %f, config = %s\n", m, n, k, best_gemm_cost_us,
                best_gemm.first.to_string().c_str());
            int loop = 1;
            if (check_best_gemm_loop_flag)
            {
                loop = 10000;
            }
            for (int l = 0; l < loop; l++)
            {
                run_quant_test(best_gemm.first, best_gemm.second, m, n, k,
                    check_best_gemm_loop_flag || check_best_gemm_flag, false);
            }
        }
        prev_m = m;
    }
    return 0;
}
