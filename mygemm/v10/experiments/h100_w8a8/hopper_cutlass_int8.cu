#include "hopper_cutlass_int8.cuh"

#include <cute/tensor.hpp>

#include <cutlass/cutlass.h>
#include <cutlass/arch/arch.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/kernel/sm90_tile_scheduler.hpp>
#include <cutlass/kernel_hardware_info.h>
#include <cutlass/numeric_types.h>
#include <cutlass/util/packed_stride.hpp>

#if defined(MYGEMM_VLLM_CUTLASS_REPRO)
#include "cutlass_extensions/epilogue/broadcast_load_epilogue_c3x.hpp"
#include <cstdio>
#include <utility>
#endif

#include <stdexcept>
#include <string>
#include <type_traits>

#if !defined(MYGEMM_HOPPER_AUTO) && !defined(MYGEMM_HOPPER_M_TILE) \
    && !defined(MYGEMM_VLLM_CUTLASS_REPRO)
#error "Set MYGEMM_HOPPER_M_TILE or enable MYGEMM_HOPPER_AUTO"
#endif

namespace deepseek_gemm::h100_experiment
{
namespace
{
#if defined(MYGEMM_HOPPER_M_TILE)
constexpr int kM = MYGEMM_HOPPER_M_TILE;
#endif
constexpr int kN = 4096;
constexpr int kK = 4096;
constexpr int kAlignmentAB = 16;
constexpr int kAlignmentD = 8;

using ElementAB = int8_t;
using ElementAcc = int32_t;
using ElementD = cutlass::bfloat16_t;
using StrideD = cute::Stride<int64_t, cute::_1, cute::_0>;

template <class T>
struct TypeTag
{
    using type = T;
};

#if defined(MYGEMM_VLLM_CUTLASS_REPRO)
template <class Kernel>
struct EnableSm90OrLater : Kernel
{
    template <class... Args>
    CUTLASS_DEVICE void operator()(Args&&... args)
    {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 900
        Kernel::operator()(std::forward<Args>(args)...);
#else
        printf("This kernel only supports sm >= 90.\n");
        asm("trap;");
#endif
#endif
    }
};
#endif

template <class Output, class Tile>
struct ScaledEpilogue
{
    using Accum = cutlass::epilogue::fusion::Sm90AccFetch;
#if defined(MYGEMM_VLLM_CUTLASS_REPRO)
    using ScaleA = cutlass::epilogue::fusion::Sm90ColOrScalarBroadcast<0, Tile, float,
        cute::Stride<cute::_1, cute::_0, cute::_0>>;
    using ScaleB = cutlass::epilogue::fusion::Sm90RowOrScalarBroadcast<0, Tile, float,
        cute::Stride<cute::_0, cute::_1, cute::_0>>;
#else
    using ScaleA = cutlass::epilogue::fusion::Sm90ColBroadcast<0, Tile, float, float,
        cute::Stride<cute::_1, cute::_0, cute::_0>, 4>;
    using ScaleB = cutlass::epilogue::fusion::Sm90RowBroadcast<0, Tile, float, float,
        cute::Stride<cute::_0, cute::_1, cute::_0>, 4>;
#endif
    using MultiplyFloat = cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, float, float,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using ScaleAccumulator = cutlass::epilogue::fusion::Sm90EVT<MultiplyFloat, ScaleB, Accum>;
    using MultiplyOutput = cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, Output, float,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVTCompute = cutlass::epilogue::fusion::Sm90EVT<MultiplyOutput, ScaleA, ScaleAccumulator>;
    using Arguments = typename EVTCompute::Arguments;

    static Arguments make_arguments(float const* a_scale, float const* b_scale, int m)
    {
#if defined(MYGEMM_VLLM_CUTLASS_REPRO)
        typename ScaleAccumulator::Arguments inner{
            typename ScaleB::Arguments{b_scale, kN != 1}, {}, {}};
        return Arguments{typename ScaleA::Arguments{a_scale, m != 1}, inner, {}};
#else
        (void) m;
        typename ScaleAccumulator::Arguments inner{typename ScaleB::Arguments{b_scale}, {}, {}};
        return Arguments{typename ScaleA::Arguments{a_scale}, inner, {}};
#endif
    }
};

template <int M_TILE, int N_TILE, int K_TILE, int CLUSTER_M, int CLUSTER_N, class KernelSchedule>
struct HopperGemm
{
    using Tile = cute::Shape<cute::Int<M_TILE>, cute::Int<N_TILE>, cute::Int<K_TILE>>;
    using ClusterShape = cute::Shape<cute::Int<CLUSTER_M>, cute::Int<CLUSTER_N>, cute::_1>;
    using Epilogue = ScaledEpilogue<ElementD, Tile>;
    using StrideC = StrideD;
    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, float, void, StrideC,
        kAlignmentD, ElementD, StrideD, kAlignmentD, cutlass::epilogue::TmaWarpSpecialized,
        typename Epilogue::EVTCompute>::CollectiveOp;
    using MainloopStages = cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>;
    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, ElementAB, cutlass::layout::RowMajor,
        kAlignmentAB, ElementAB, cutlass::layout::ColumnMajor, kAlignmentAB, ElementAcc, Tile,
        ClusterShape, MainloopStages, KernelSchedule>::CollectiveOp;
    using KernelType = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>,
        CollectiveMainloop, CollectiveEpilogue, cutlass::gemm::PersistentScheduler>;
#if defined(MYGEMM_VLLM_CUTLASS_REPRO)
    struct GemmKernel : EnableSm90OrLater<KernelType>
    {
    };
#else
    using GemmKernel = KernelType;
#endif
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    static constexpr HopperConfigInfo config_info()
    {
        return {M_TILE, N_TILE, K_TILE, CLUSTER_M, CLUSTER_N,
            std::is_same<KernelSchedule, cutlass::gemm::KernelTmaWarpSpecializedPingpong>::value};
    }

    static typename GemmKernel::Arguments make_arguments(int m, void const* a, void const* a_scale,
        void const* b, void const* b_scale, void* output)
    {
        cute::Shape<int, int, int, int> problem{m, kN, kK, 1};
        auto stride_a = cutlass::make_cute_packed_stride(typename GemmKernel::StrideA{},
            cute::make_shape(m, kK, 1));
        auto stride_b = cutlass::make_cute_packed_stride(typename GemmKernel::StrideB{},
            cute::make_shape(kN, kK, 1));
        auto stride_d = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, kN, 1));

        typename GemmKernel::MainloopArguments mainloop{
            static_cast<ElementAB const*>(a), stride_a, static_cast<ElementAB const*>(b), stride_b};
        typename GemmKernel::EpilogueArguments epilogue{
            Epilogue::make_arguments(static_cast<float const*>(a_scale),
                static_cast<float const*>(b_scale), m),
#if defined(MYGEMM_VLLM_CUTLASS_REPRO)
            static_cast<ElementD*>(output), stride_d,
#else
            nullptr, stride_d,
#endif
            static_cast<ElementD*>(output), stride_d};
        cutlass::KernelHardwareInfo hardware;
#if defined(MYGEMM_VLLM_CUTLASS_REPRO)
        typename GemmKernel::TileSchedulerArguments scheduler{};
        return {cutlass::gemm::GemmUniversalMode::kGemm, problem, mainloop, epilogue, hardware,
            scheduler};
#else
        return {cutlass::gemm::GemmUniversalMode::kGemm, problem, mainloop, epilogue, hardware};
#endif
    }

    static size_t workspace_bytes(int m)
    {
        Gemm gemm;
        auto arguments = make_arguments(m, nullptr, nullptr, nullptr, nullptr, nullptr);
        return gemm.get_workspace_size(arguments);
    }

    static void run(int m, void* workspace, void const* a, void const* a_scale, void const* b,
        void const* b_scale, void* output, cudaStream_t stream)
    {
        Gemm gemm;
        auto arguments = make_arguments(m, a, a_scale, b, b_scale, output);
        auto status = gemm.can_implement(arguments);
        if (status != cutlass::Status::kSuccess)
            throw std::runtime_error(std::string("CUTLASS can_implement failed: ")
                + cutlassGetStatusString(status));
        auto const required = gemm.get_workspace_size(arguments);
        if (required != 0 && !workspace)
            throw std::invalid_argument("CUTLASS GEMM requires a workspace pointer");
        status = gemm.run(arguments, workspace, stream);
        if (status != cutlass::Status::kSuccess)
            throw std::runtime_error(std::string("CUTLASS GEMM launch failed: ")
                + cutlassGetStatusString(status));
    }
};

template <class Fn>
void with_hopper_gemm(int m, Fn&& fn)
{
#if defined(MYGEMM_HOPPER_AUTO) || defined(MYGEMM_VLLM_CUTLASS_REPRO)
    using SmallM = HopperGemm<64, 64, 256, 1, 8, cutlass::gemm::KernelTmaWarpSpecialized>;
    using MediumM = HopperGemm<64, 64, 256, 1, 1, cutlass::gemm::KernelTmaWarpSpecialized>;
    using M128 = HopperGemm<64, 128, 128, 2, 1, cutlass::gemm::KernelTmaWarpSpecializedPingpong>;
    using LargeM = HopperGemm<128, 128, 128, 2, 1, cutlass::gemm::KernelTmaWarpSpecializedPingpong>;
    if (m <= 32)
        fn(TypeTag<SmallM>{});
    else if (m <= 64)
        fn(TypeTag<MediumM>{});
    else if (m <= 128)
        fn(TypeTag<M128>{});
    else
        fn(TypeTag<LargeM>{});
#else
    (void) m;
    using Selected = HopperGemm<kM, 128, 128, 2, 1,
        cutlass::gemm::KernelTmaWarpSpecializedPingpong>;
    fn(TypeTag<Selected>{});
#endif
}

void validate_m(int m)
{
#if defined(MYGEMM_HOPPER_AUTO) || defined(MYGEMM_VLLM_CUTLASS_REPRO)
    if (m <= 0)
        throw std::invalid_argument("Hopper CUTLASS path requires M > 0");
#else
    if (m < 128)
        throw std::invalid_argument("Hopper CUTLASS path requires M >= 128");
#endif
}

void validate_pointers(void const* a, void const* a_scale, void const* b, void const* b_scale,
    void const* output)
{
    if (!a || !a_scale || !b || !b_scale || !output)
        throw std::invalid_argument("Hopper CUTLASS GEMM received a null data pointer");
    if ((reinterpret_cast<uintptr_t>(a) & 15U) || (reinterpret_cast<uintptr_t>(b) & 15U)
        || (reinterpret_cast<uintptr_t>(a_scale) & 15U) || (reinterpret_cast<uintptr_t>(b_scale) & 15U)
        || (reinterpret_cast<uintptr_t>(output) & 15U))
        throw std::invalid_argument("Hopper CUTLASS GEMM pointers must meet 16-byte alignment");
}
}

HopperConfigInfo hopper_cutlass_config_info(int m)
{
    validate_m(m);
    HopperConfigInfo info{};
    with_hopper_gemm(m, [&](auto tag) {
        using Gemm = typename decltype(tag)::type;
        info = Gemm::config_info();
    });
    return info;
}

size_t hopper_cutlass_workspace_bytes(int m)
{
    validate_m(m);
    size_t result = 0;
    with_hopper_gemm(m, [&](auto tag) {
        using Gemm = typename decltype(tag)::type;
        result = Gemm::workspace_bytes(m);
    });
    return result;
}

void hopper_cutlass_run(int m, void* workspace, void const* a, void const* a_scale, void const* b,
    void const* b_scale, void* output, cudaStream_t stream)
{
    validate_m(m);
    validate_pointers(a, a_scale, b, b_scale, output);
    with_hopper_gemm(m, [&](auto tag) {
        using Gemm = typename decltype(tag)::type;
        Gemm::run(m, workspace, a, a_scale, b, b_scale, output, stream);
    });
}
}
