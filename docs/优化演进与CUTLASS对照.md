# mygemm H100 优化演进与 vLLM CUTLASS 对照

当前开发主线与最优统一库：**V18**（`mygemm/v18`，`latest -> v18`，全量 288-shape 同轮配对 **276/288 = 95.8%** 胜出 vLLM CUTLASS，**286/288 = 99.3% ≥ 0.98×**，最低 `0.9752×`，几何平均 **`1.0579×`**，配套表格见 [V18_vs_CUTLASS.xlsx](../results/性能对照/V18_vs_CUTLASS.xlsx)）；上一完整里程碑为 **V17**（`mygemm/v17`，**264/288 = 91.7%** 胜出，几何平均 **1.0501×**）。第 3 章逐版说明 V1–V18 的新增优化、关键代码和实测结论；第 4–7 章保留 V1/V12 基线对照与历史性能曲线；第 8 章记录 V16 复测结案、V17 `torch.profiler`/`ncu` 硬件剖析与全量实测，以及 V18 定向优化与最新全量 288-shape 同轮结果。

更新日期：2026-12-15。服务器工程位于 `/home/gehongyu/mygemm_h100_ab`，主线目录直接并列存放为 `mygemm/v1`–`mygemm/v18`（`original -> v1`，`latest -> v18`），历史中间实验与负向消融归档于 `mygemm/archive/`。下文将 288-shape 全量、小 M 子集、31 个落后 shape 与专项复测分别注明。

## 1. 整理原则和版本对应

保留一个阶段的依据是计算、搬运、流水或调度发生了可辨识的结构性变化。相互配套的小改动归入同一阶段，负向消融分支进入 `mygemm/archive/`。TMA 搬运与 producer/consumer 流水拆成两个阶段，便于理解二者各自负责什么。

| 当前目录 | 主要机制 | 实测范围 / 定位 | 日常入口 |
| --- | --- | --- | --- |
| `mygemm/v1` | 原版 warp MMA 基线 | V1 基线 | `build.sh` |
| `mygemm/v2` | INT32 全 K 累加、安全选择和直接 epilogue | 消除热循环 FP32 转换 | `build.sh` |
| `mygemm/v3` | 16B 搬运、MMA K32、ldmatrix、launch bounds | Warp MMA 成熟版 | `build.sh` |
| `mygemm/v4` | WGMMA warpgroup 计算，保留 `cp.async` | 切换 Hopper WGMMA | `build.sh` |
| `mygemm/v5` | TMA tile 搬运 | 切换 TMA 搬运 | `build.sh` |
| `mygemm/v6` | 多级流水、独立 producer、TMA 输出和 tile 调度 | 流水与输出写回完善 | `build.sh` |
| `mygemm/v7` | Persistent Pingpong、cluster2 和六级流水 | 跨 tile 重叠执行 | `build.sh` |
| `mygemm/v8` | Scale 广播、两种执行实例和参数生成式调优 | 统一入口建立 | `autotune.sh` |
| `mygemm/v9` | Warp MMA 与 WGMMA 联合分阶段调优；按 N/K 完成全部 stage；按 M 筛选 | 首次全量 288-shape 联合调优 | [autotune.sh](../mygemm/v9/autotune.sh) |
| `mygemm/v10` | persistent 调度、P3–P6、TileM=64/128、stage 索引广播 | 调度空间全面开放 | [autotune.sh](../mygemm/v10/autotune.sh) |
| `mygemm/v11` | A-scale 策略、单/双输出缓冲与安全索引快路径 | Epilogue 策略可搜索 | [autotune.sh](../mygemm/v11/autotune.sh) |
| `mygemm/v12` | 独立 consumer 尾波调度、完整 M tile 快路径、首 K 块剥离及 scale 寄存器复用 | 目标 shape 距 CUTLASS ~1%；全量 127/288 | [优化报告](V12目标shape优化报告.md) |
| `mygemm/v13` | 小 M 转置 WGMMA（`Cᵀ = B × Aᵀ`）、DP4A 与逐 shape 选型 | 192 个小 M（`M≤16`）100% 胜出 CUTLASS | `mygemm/v13` |
| `mygemm/v14` | 多级 Cluster（4/8/16）、B Multicast 与转置覆盖扩至 `M≤128` | 288-shape 全量同轮 **257/288 (89.2%)**，1.0483× | `mygemm/v14` |
| `mygemm/v15` | 宽输出 tile `64×256×128` Persistent Pingpong | 宽 N 场景增强 A 复用 | `mygemm/v15` |
| `mygemm/v16` | 分路线 Stage 调优引擎（6 family 独立父池、TopK 收缩、中位数 retain、受限 Split-K2） | 搜索稳定性与收敛效率重构 | `mygemm/v16` |
| `mygemm/v17` | 深流水（`Stages=6..9`）、`warp-uniform` 流水线、STMatrix/TryWait/ScaleRegs 预取与 Cluster4/8 分流 | 288-shape 全量同轮 **264/288 (91.7%)**，1.0501× | `mygemm/v17` |
| `mygemm/v18` | `M≥8192 && N≥12800` 守卫式 2D Swizzle、非 persistent `64×64×256` 预取/半 epilogue、`Raster` 守卫式满波相邻调度（`m_tiles<32\|\|n_tiles>=64`）、主循环清理与决赛多样性/热稳态预热 | **288-shape 全量同轮 276/288 (95.8%)，1.0579×（最新推荐库）** | `mygemm/v18` |


版本表中的 V1–V18 直接对应服务器 `mygemm/v1`–`mygemm/v18` 并列目录。WGMMA 引入了新的线程片段、shared 布局和同步关系，前面的 warp MMA 细节会随架构切换而重写。不能把编号理解为把所有旧指令机械叠加到新实现上，也不能只凭编号断言每个 shape 都更快。

## 2. 比较口径

本项目测试的是已量化输入的 per-channel W8A8 GEMM，逻辑为 C[m,n] = BF16(sum_k A[m,k] × B[n,k] × SFA[m] × SFB[n])。

| 数据 | 类型与形状 | 说明 |
| --- | --- | --- |
| A | INT8 [M,K] | 行连续 |
| B | INT8 [N,K] | 权重物理布局，GEMM 中等效为逻辑列主序 [K,N] |
| SFA | FP32 [M] | 每个 A 行一个 scale |
| SFB | FP32 [N] | 每个权重通道一个 scale |
| C | BF16 [M,N] | 输出，当前基准无 bias、无 zero-point |

全量调优覆盖 12 组 N/K 和 24 个 M，共 288 个 shape。性能测量包含被测算子的执行及其必要规约，输入随机生成、量化和正确性参考计算在计时外。代码以 2MNK 计数并使用 TFLOPS 标签，INT8 运算的单位也可写 TOPS。

对照对象是实际 Python 基准加载的 vLLM cutlass_scaled_mm。服务器 vllm_cutlass/cutlass 指向 CUTLASS 4.4.2 模板。vllm_cutlass/source/ 中的 hopper_cutlass_int8.cu 是项目内 C++ 复现实验，固定 N=K=4096。本文引用它来解释 CollectiveBuilder、epilogue 和该 shape 的配置。它的四个按 M 分支不能代表实际 vLLM wheel 在全部 12 组 N/K 上的选型。

代码位置 [vllm_cutlass/bench.py 第 47 行](../vllm_cutlass/bench.py#L47)。

~~~cpp
    b = weight.T
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    op(out, a, b, a_scale, b_scale, None)

    # Sample rows and columns across the output. FP64 gives exact integer dots.
~~~

## 3. 各阶段的优化和代码

### 3.1 v1 原版——warp MMA 与双缓冲

每个 warp 发 m8n8k16 INT8 MMA，得到 INT32 partial。每个 K tile 完成后将 partial 转 FP32，再累加进长期保存的 C_acc。shared-to-register 的显式片段加载、每 tile 的类型转换和浮点累加都在 K 热循环中。

A/B 采用线程级 4B cp.async 和 CTA 双缓冲。K slice 将 CTA 内不同 warp 分配给不同 K 段，再在 shared 中求和。K split 让不同 CTA 分担 K，各自把已缩放的 FP32 partial 写进 workspace，再启动 reduce 输出 BF16。这些路径增加并行度，也增加同步、中间读写和启动成本，具体取决于配置。

代码位置 [mygemm/v1/mygemm/int8_gemm.cuh 第 210 行](../mygemm/v1/mygemm/int8_gemm.cuh#L210)。

~~~cpp
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(acc[0]), "+r"(acc[1])
        : "r"(a), "r"(b));
~~~

代码位置 [mygemm/v1/mygemm/int8_gemm.cuh 第 490 行](../mygemm/v1/mygemm/int8_gemm.cuh#L490)。

~~~cpp
                        C_acc[i][j][v] += static_cast<float>(C_partial[i][j][v]);
                }
~~~

代码位置 [mygemm/v1/mygemm/int8_gemm.cuh 第 718 行](../mygemm/v1/mygemm/int8_gemm.cuh#L718)。

~~~cpp
    if constexpr (K_SPLIT_COUNT > 1)
    {
        if (cudaPeekAtLastError() != cudaSuccess)
            return;
        auto reduce = Dispatcher::Instance().get_best_reduce(M, N, K_SPLIT_COUNT);
        if (!reduce)
            throw std::runtime_error("no K-split reduction kernel is registered");
        reduce(C_ptr, ksplit_workspace, K_SPLIT_COUNT, size_t(M) * N, stream);
    }
~~~

### 3.2 v2——把转换移出 K 热循环，减少输出周转

在安全 INT32 累加范围内，直接把所有 K tile 的整数和保存在 C_acc，直到 epilogue 才转 FP32、乘 scale。主机按当前实际 K 工作范围选择安全的模板特化，超出安全界时保留浮点分段累加。每项最坏乘积为 (-128)×(-128)=16384，完整整数累加的保守 K 上界为 floor((2^31−1)/16384)=131071。

单 K slice 配置不需要在多个 slice 之间合并输出，直接按线程持有的累加片段映射输出坐标，省去原有一次 shared 输出周转。K slice>1 和 K split>1 的必要规约仍按原逻辑执行。此改动减少热循环转换和 epilogue 访存，不能单独解决原版主循环的指令和搬运瓶颈。

代码位置 [mygemm/v2/mygemm/int8_gemm.cuh 第 439 行](../mygemm/v2/mygemm/int8_gemm.cuh#L439)。

~~~cpp
    using Accumulator = std::conditional_t<SAFE_INT32_ACCUM, int32_t, float>;
    Accumulator C_acc[M_MMA_COUNT][N_MMA_COUNT][C_ELEMS_PER_MMA] = {};
~~~

代码位置 [mygemm/v2/mygemm/int8_gemm.cuh 第 482 行](../mygemm/v2/mygemm/int8_gemm.cuh#L482)。

~~~cpp
                        if constexpr (SAFE_INT32_ACCUM)
                            mma_s8(C_acc[i][j], a_frag[i], b_frag[j]);
                        else
                            mma_s8(C_partial[i][j], a_frag[i], b_frag[j]);
                    }
~~~

代码位置 [mygemm/v2/mygemm/int8_gemm.cuh 第 512 行](../mygemm/v2/mygemm/int8_gemm.cuh#L512)。

~~~cpp
    if constexpr (K_SLICE_COUNT == 1)
    {
        constexpr bool IS_BF16 = std::is_same_v<C_TYPE, __nv_bfloat16>;
        constexpr bool USE_BF16_PAIR = IS_BF16 && N_PER_BLOCK >= 64;
        static_assert(IS_BF16 || std::is_same_v<C_TYPE, float>);

~~~

### 3.3 v3——完善 warp MMA 路线

本阶段合并四个配套改动。对齐的 A/B 使用每线程 16B cp.async，减少发起同等字节量所需的搬运指令。适用的 warp tile 使用 m16n8k32，减少覆盖同一矩阵 tile 所需的 MMA 指令。ldmatrix.x4/x2 协同从 shared 取得符合 MMA 布局的 A/B 寄存器片段。launch_bounds 给编译器资源预算，改善大 CTA 的驻留条件。

这些改动相互影响。更大的 MMA 会改变片段数和寄存器需求，搬运与 ldmatrix 必须匹配数据布局。launch_bounds 的第二个参数表达编译资源目标，实际驻留还受 shared、寄存器分配粒度和设备限制影响。历史上单改 MMA 的消融并未在所有点获益，因此保留累积落点。

代码位置 [mygemm/v3/mygemm/int8_gemm.cuh 第 221 行](../mygemm/v3/mygemm/int8_gemm.cuh#L221)。

~~~cpp
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(acc0[0]), "+r"(acc0[1]), "+r"(acc1[0]), "+r"(acc1[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
~~~

代码位置 [mygemm/v3/mygemm/int8_gemm.cuh 第 231 行](../mygemm/v3/mygemm/int8_gemm.cuh#L231)。

~~~cpp
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
        : "r"(shared_addr)
~~~

代码位置 [mygemm/v3/mygemm/int8_gemm.cuh 第 390 行](../mygemm/v3/mygemm/int8_gemm.cuh#L390)。

~~~cpp
__global__ __launch_bounds__((M_PER_BLOCK / M_PER_WARP) * (N_PER_BLOCK / N_PER_WARP)
    * K_ARGS::K_SLICE_COUNT * gemm_cuda_detail::WARP_SIZE,
    (M_PER_BLOCK / M_PER_WARP) * (N_PER_BLOCK / N_PER_WARP) * K_ARGS::K_SLICE_COUNT == 16 ? 2 : 1)
void int8_gemm_perchannel_kernel(int8_t const* A_ptr, float const* SFA_ptr, int8_t const* B_ptr,
~~~

### 3.4 v4——转向 WGMMA

从一个 warp 的 MMA 变为四个 warp、128 个线程组成的 warpgroup WGMMA。INT8 shared/shared WGMMA 通过共享内存描述符读取 A/B。计算线程省去旧路线中为每个 MMA 单独显式读取 A/B 寄存器片段的部分工作。

本阶段仍用 16B cp.async 和双缓冲。使用 WGMMA 后仍必须安排足够的 CTA、搬运流水和正确的 fence/commit/wait。历史中大 M 的收益与小 M 退化同时出现，不能把“采用 WGMMA”直接等同于达到 CUTLASS 的性能。

代码位置 [mygemm/v4/experiments/h100_w8a8/native_sm90_int8.cu 第 294 行](../mygemm/v4/experiments/h100_w8a8/native_sm90_int8.cu#L294)。

~~~cpp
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
~~~

### 3.5 v5——单独引入 TMA

TMA 由少量线程提交 tensor map 描述的整块搬运。tensor map 指定全局形状、stride、box 与 swizzle，事务 barrier 按字节数确认 A/B 已到达 shared。它减少逐线程地址计算和搬运指令发起，把规则的 tile 复制交给硬件。cp.async 的双缓冲与 TMA 的多级流水可以解决相近的延迟隐藏问题，但指令、描述符、同步和布局约束不同。

本阶段选择 tma 模式，仍是较浅流水，用来保留“换搬运机制”这一清楚的实现边界。更复杂的 producer/consumer 分工在下一阶段引入。

代码位置 [mygemm/v5/experiments/h100_w8a8/native_sm90_tma.cuh 第 33 行](../mygemm/v5/experiments/h100_w8a8/native_sm90_tma.cuh#L33)。

~~~cpp
        uint64_t const shape[] = {Columns, rows};
        uint64_t const strides[] = {Columns * element_bytes};
        uint32_t const box[] = {128 / element_bytes, RowsPerTile};
        uint32_t const step[] = {1, 1};
        CUtensorMap descriptor{};
        auto status = cutlass::call_cuTensorMapEncodeTiled(&descriptor, type, 2,
            const_cast<void*>(pointer), shape, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (status != CUDA_SUCCESS)
            throw std::runtime_error("SM90 tensor map encoding failed");
~~~

代码位置 [mygemm/v5/experiments/h100_w8a8/native_sm90_int8.cu 第 565 行](../mygemm/v5/experiments/h100_w8a8/native_sm90_int8.cu#L565)。

~~~cpp
#elif defined(MYGEMM_NATIVE_TMA)
    return {"native_sm90_64x128x128_tma_wgmma", launch_tma<64, 128, 2, false>};
#else
~~~

### 3.6 v6——TMA 多级流水、producer/consumer 与 tile 调度

把 A/B 缓冲扩成多个 stage。producer 在 stage 被释放后提交下一块 TMA，consumer 等待数据就绪后发 WGMMA，并在异步读取结束后释放对应 stage。代码区分“搬运已经写完”与“WGMMA 已不再读取”，减少每轮 K 的全 CTA 会合。

对于 128 行 tile，两个计算 warpgroup 分别计算同一输出 tile 的上下 64 行，复用 B 的 shared tile。大 M 使用 TMA store，把 BF16 输出按 SW128 布局放进可复用的 shared 空间后写回。按 M 选择 tile 和 K tile，同时在大 M 下比较 MGroup 排布，改善 CTA 对 A/B 与缓存的访问局部性。

三级、四级、六级流水的 shared 占用和并发能力不同，级数更多需要实测收益支撑。本阶段采用历史 tuned 的有效派发，单独的 multicast 消融保存在历史记录中。

代码位置 [mygemm/v6/experiments/h100_w8a8/native_sm90_int8.cu 第 229 行](../mygemm/v6/experiments/h100_w8a8/native_sm90_int8.cu#L229)。

~~~cpp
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
~~~

代码位置 [mygemm/v6/experiments/h100_w8a8/native_sm90_int8.cu 第 539 行](../mygemm/v6/experiments/h100_w8a8/native_sm90_int8.cu#L539)。

~~~cpp
#if defined(MYGEMM_NATIVE_TUNED)
    if (m >= 4096)
        return {"native_sm90_128x128x128_tma_wgmma_pipeline3_2wg_tma_store_mgroup16",
            launch_tma<128, 128, 3, true, true, true, false, 128, 16>};
#endif
    return {"native_sm90_128x128x128_tma_wgmma_pipeline3_2wg_tma_store", launch_tma<128, 128, 3, true, true, true>};
#endif
~~~

### 3.7 v7——Persistent Pingpong

普通单 tile 路径中，一个 CTA 完成一个 C tile 后退出。Persistent 路径限制启动 CTA 数量，使每个 CTA 以步长遍历多个输出任务。此处每个输出 tile 仍由本 CTA 完成完整 K。

每个 CTA 有 384 个线程，包括一个 128 线程 producer warpgroup 和两个各 128 线程的计算 warpgroup。两个计算组分别负责不同的 128×128 输出 tile，通过顺序 barrier 交替推进。上一组的转换和写回可以与另一组的主循环重叠。A/B 的六级缓冲解决跨 K tile 的搬运窗口，Pingpong 解决计算组跨输出 tile 的重叠，它们处于不同层次。

cluster 由两个 CTA 组成，计算相同 N 区域、不同 M 区域，各自处理 A，并合作 multicast B。双输出 shared 缓冲允许两半输出在转换与 TMA store 之间交叠。最后引入 CUTLASS 的 PipelineTmaAsync 管理事务 stage 的生产、消费与释放。cluster 同步、输出任务数量和 tile 配对都有成本，适用性取决于 shape。

代码位置 [mygemm/v7/experiments/h100_w8a8/native_sm90_pingpong.cu 第 27 行](../mygemm/v7/experiments/h100_w8a8/native_sm90_pingpong.cu#L27)。

~~~cpp
constexpr int kTileM = 128;
constexpr int kTileN = 128;
constexpr int kTileK = 128;
constexpr int kStages = 6;
constexpr int kProducerThreads = 128;
constexpr int kConsumerThreads = 128;
constexpr int kThreads = kProducerThreads + 2 * kConsumerThreads;
constexpr int kN = 4096;
constexpr int kK = 4096;
~~~

代码位置 [mygemm/v7/experiments/h100_w8a8/native_sm90_pingpong.cu 第 57 行](../mygemm/v7/experiments/h100_w8a8/native_sm90_pingpong.cu#L57)。

~~~cpp
using TmaPipeline = cutlass::PipelineTmaAsync<kStages>;

~~~

### 3.8 v8 历史版——Scale 与 WGMMA 路径整合

V8 在 V7 的基础上，将单 tile 和 Persistent Pingpong 组织到同一模板入口；编译时生成不同实例，并对通道 scale 的加载和复用进行优化。两条路径仍有各自的计算和调度实现，使用 TMA、WGMMA、多级流水以及 CUTLASS 的底层组件。

```cpp
if constexpr (Persistent) {
    native_sm90_pingpong_detail::native_sm90_pingpong_body<true, false>(...);
} else {
    native_sm90_int8_tma_body<...>(...);
}
```

代码入口：[native_sm90_int8.cu](../mygemm/v8/experiments/h100_w8a8/native_sm90_int8.cu#L498)；scale 加载和反量化：[单 tile 路径](../mygemm/v8/experiments/h100_w8a8/native_sm90_int8.cu#L393)、[Pingpong 路径](../mygemm/v8/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L384)。这是示意代码，参数以源码为准。

V8 的离线候选主要覆盖 WGMMA 路径；V9 进一步引入 Warp MMA 候选并统一调优，见第 3.9 节。

### 3.9 v9——联合调优 Warp MMA 和 WGMMA

V9 把 Warp MMA 与 WGMMA 两套 kernel 作为独立 family 加入同一分 stage 调优：小 M 可以选择较小的 Warp MMA tile，中大 M 也可选 TMA/WGMMA。每个 N/K 完成各阶段后再进入下一组，逐 M 筛选、配置去重，并跨 stage 合并结果；同一 N/K 中各 M 的保留配置取并集以生成下一轮候选。代码中的 stage 1 扩展 K slice，stage 2 扩展 K split。

代码位置：[V9 候选生成](../mygemm/v9/experiments/h100_w8a8/latest_tuning.py)。V12 对应的 Warp family 阶段生成逻辑如下：

```python
                if stage == 1:
                    for count, size in product(slices, sizes):
                        yield c._replace(slices=count, slice_size=size)
                elif stage == 2:
                    for split in splits:
                        yield c._replace(split=split)
```

### 3.10 v10——Persistent tile、流水深度与 CTA 网格调度

V10 的核心变化是让 WGMMA Pingpong kernel 的 tile、K 流水深度和 CTA 工作队列都能进入 autotune。这里的 `TileM/TileN` 是一个输出 tile 覆盖的行列数，`TileK` 是每次 TMA 搬入并参与 WGMMA 的 K 深度；`Stages` 是 A/B 在 shared memory 中可轮换使用的缓冲级数。增加 `Stages` 可以给 producer 更多时间预取后续 K tile，但同时增加 shared-memory 占用，可能降低每个 SM 可驻留的 CTA 数，所以不能只看“级数越多越好”。

V10 候选按以下顺序逐步扩展；每一轮只以保留下来的 parent 配置为基础，过滤后再测试：

| Stage | 变化的参数 | 实际枚举内容 | 作用 |
|---|---|---|---|
| Base | `TileM`, `TileN` | `(64,32)`, `(64,64)`, `(64,128)`, `(128,128)` | 建立输出 tile 基线；起始空间刻意较小 |
| 1 | `TileK` | `128`, `256` | 比较每次 K 搬运/计算块的大小 |
| 2 | `Stages` | `3`, `4`, `5`, `6` | 比较 pipeline 缓冲深度及其 shared-memory/occupancy 代价 |
| 3 | `TmaStore` | 对 `TileN` 可按 64 列分段的配置测 `0/1`；否则只测 `0` | 比较输出经常规写回或 TMA store 的路径 |
| 4 | 保留 parent，并增加 `MGroup`、persistent 候选 | 只有 `128×128` 且 `TmaStore=1` 的 parent 增加 `MGroup=8/16`；另加入 `TileM=64/128, TileN=128, TmaStore=1, Stages=3..6` 的 persistent 候选 | 搜索 grouped raster 以及常驻 CTA 的任务分配方式 |

Stage 4 有两部分：它先保留本轮 parent（满足条件时附加 `MGroup` 变体），又额外生成 persistent 候选。因此 persistent 种子不是从每个普通 parent 做完整笛卡尔积得来。候选还需通过 `supports()`：N/K 对齐、INT32 累加范围、shared-memory 不超过 224 KiB，以及 cluster/persistent tile 数量约束等；不合法配置不会进入编译和测速。

四种 `persistent` 编号由 launch 分支具体映射，区别是 tile 遍历顺序与 CTA grid 大小：

| `persistent` | Raster | `GridFraction` | 直观含义 |
|---:|---|---:|---|
| 1 | 关闭 | 4/4 | 普通顺序，使用 occupancy 估计的完整 CTA 网格 |
| 2 | 开启 | 4/4 | raster 顺序，完整 CTA 网格 |
| 3 | 关闭 | 2/4 | 普通顺序，约一半 CTA 网格 |
| 4 | 关闭 | 3/4 | 普通顺序，约四分之三 CTA 网格 |

Host 先用 `SM 数 × 每 SM 可驻留 CTA 数` 得到 `sm_blocks`，向下调整为偶数，再乘 `GridFraction/4` 并再次向下取偶数；cluster2 要求 CTA 成对，因此不能任意使用奇数网格。实际 grid 还会受输出 pair 数限制。消费者根据 pipeline sequence 找到 shared-memory stage；cluster pipeline 路径由 lane 0 读取 `consumer_read_state.index()` 并广播给 warp。V10 两个重点 shape 的历史 winner 是 `TileM=128/Stages=6/GridFraction=3/4`；这只说明该测试条件下该组合最快，不能推出 TileM64 或其他 shape 的胜负。

代码位置：[V10 候选生成](../mygemm/v10/experiments/h100_w8a8/latest_tuning.py#L115)、[V10 CTA 网格选择](../mygemm/v10/experiments/h100_w8a8/native_sm90_int8.cu#L693)、[V10 consumer pipeline](../mygemm/v10/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L313)。

```cpp
uint64_t const scaled_blocks = (available_blocks * GridFraction / 4) & ~uint64_t(1);
uint64_t const desired_blocks = scaled_blocks < 2 ? 2 : scaled_blocks;
int const stage = Clustered
    ? __shfl_sync(0xffffffff, consumer_read_state.index(), 0)
    : static_cast<int>(sequence % Stages);
```

### 3.11 v11——A scale 缓存位置与 epilogue 双缓冲

V11 沿用 V10 的 TMA producer、WGMMA consumer、persistent job 分配和 K 主循环；它把注意力放在 epilogue 的 scale 读取和 BF16 写回。一个输出元素需要 `acc × SFA[row] × SFB[col]`：同一行的 A scale 会用于 tile 中多个列，同一列的 B scale 会用于多个行。如果每算一对输出都重新从 global memory 取 scale，就会重复做相同地址的加载。V11 把 A scale 的保存位置做成编译期策略：

| `AScalePolicy` | A scale 的读取/复用位置 | 代价与适用性 |
|---:|---|---|
| 0 | epilogue 计算输出时直接读 global memory | 不占额外 scale shared/register 缓冲，重复访问较多；是基准策略 |
| 1 | consumer warpgroup 协作把本 tile 的 A scale 放进 `values[wg][row]` shared 缓冲，再经 NamedBarrier 同步读取 | 减少重复 global load；增加 shared 存储、协作加载与同步，只对 clustered 配置开放 |
| 2 | 每个线程把自己输出片段会复用的 A scale 预取到局部寄存器数组 | 减少重复 global load 和 shared 同步；增加每线程寄存器及索引工作，可能影响 occupancy |

这三种选择只改变 scale 的存放和读取，不改变量化精度、scale 类型（FP32）或输出结果类型（BF16）。其收益取决于 tile 映射、重复次数、访存代价和寄存器压力，不应按策略编号判断快慢。

`OutputStages=1/2` 则控制 BF16 中间输出的 shared-memory 缓冲个数。一个 `TileN=128` 的输出 tile 在 N 方向分成两个 64 列 half：consumer 先转换一半累加器，写入 shared 并发起 TMA store，再处理另一半。单缓冲时，同一片 shared 还没被 TMA 读完就不能覆盖，所以需要等待 store 完成；双缓冲时两半使用不同缓冲区，第一半 store 有机会与第二半的 FP32 scale/转 BF16 重叠。双缓冲额外占 shared，且最终仍要等写回完成，所以不保证对所有 shape 有收益。

Stage 5 只对保留下来的 persistent 配置细化 epilogue：枚举 `AScalePolicy={0,1,2}` 与 `OutputStages={1,2}`，每个 parent 最多扩成 6 个组合；非 persistent 配置固定用 `0/2`。因此这是沿 parent 收窄后的局部搜索，不是对全空间重新做笛卡尔积。V11 还加入 job 坐标的 32-bit 快路径：任务编号不超过 `0xffffffff` 时使用 32-bit 除法/取余，超过时仍使用 64-bit，坐标语义和遍历顺序不变。

代码位置：[V11 scale shared 存储与输出缓冲](../mygemm/v11/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L73)、[V11 scale/epilogue](../mygemm/v11/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L429)、[V11 Stage 5 候选](../mygemm/v11/experiments/h100_w8a8/latest_tuning.py#L142)。两个目标 shape 的 V11 winner 仍选择 `AScalePolicy=0, OutputStages=2`；新增策略没有在这两个 shape 上胜出，见第 7.2 节。这个结果不代表它们在其他 shape 上无用。

```python
elif stage == 5:
    if config.persistent:
        for a_scale_policy, output_stages in product((0, 1, 2), (1, 2)):
            yield config._replace(a_scale_policy=a_scale_policy, output_stages=output_stages)
```

### 3.12 v12——consumer 独立尾波、完整 M 快路径与 scale 重用

V12 保留 V11 的 kernel 主体和分 stage 搜索流程，针对 `1024×5120×2048`、`2048×2560×5120` 的性能差距，把改动落在 cluster2 的工作分配、满 M tile 的边界处理、MMA 首块路径和 epilogue scale 重用。调优和最终统一库构建都打开 `GRID_STRIDE`、`FULL_M_FASTPATH`、`MMA_PROLOGUE`、`SCALE_REGS`；这些是 V12 kernel 编译选项，不是每个候选单独开关。Stage 候选仍由 parent 和资源约束逐轮筛选。

**1. Cluster2 中让两个 consumer warpgroup 各自取 tile。** 设 `cluster_m=2`、`pair_stride=gridDim.x/cluster_m`、`first_pair=blockIdx.x/cluster_m`。V12 先把整个输出空间展平为 `total_jobs=(m_tiles/cluster_m)×n_tiles`；每一轮的起点按 `round_step=2×pair_stride` 前进，warpgroup `wg` 取 `job=round_base+wg×pair_stride`。这样两个 consumer 各自拿一个 tile 编号，不必要求最后一轮一定凑齐一对。若 `job>=total_jobs`，consumer 跳过它；producer 对应分支也跳过，不提交无效 TMA，也不推进这个无效 job 的 K 序号。有效 job 仍按原顺序执行 TMA、pipeline wait/release、WGMMA 和 cluster 同步，算法没有省掉有效 tile 的同步。

在 `320` 个输出 tile、`132` 个 CTA 的示例中，成对分配会留下不均匀尾波，最忙 CTA 理论上要处理 4 个 tile；每个 consumer 独立领取后最多处理 3 个。它降低的是队尾工作量不平衡，不改变 tile 数或总乘加次数。实际收益仍要看总 job 数、M/N tile 数和 CTA 网格。

代码位置：[V12 producer job 分配](../mygemm/v12/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L344)、[V12 consumer job 分配](../mygemm/v12/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L475)。

```cpp
job = round_base + static_cast<uint64_t>(wg) * pair_stride;
if (job >= total_jobs)
    continue;
```

**2. `FullM` 满 tile 特化。** Host 只在 `M % TileM == 0` 时实例化/选择 `FullM=true`。这时每个 M tile 都完整，epilogue 访问 `SFA[global_m]` 和写输出时可编译掉 `global_m < M` 的逐行保护；如果 M 不是 TileM 的整数倍，则保留带 guard 的实例，防止最后一个 tile 越界。它只删掉可证明冗余的行尾判断，不改变尾 tile 行为。

**3. 把每个 job 的第一个 K tile 移出热循环。** 首 tile 的首个 MMA 子片段把 accumulator 设为 `ScaleOut::Zero`，同 tile 后续 K 子片段设为 `One`；后面所有 K tile 都只用 `One` 累加。原来通用循环每次都要判断是否为首 tile/首子片段；prologue 将这段特例单独展开，主循环不再带首块判断。`warpgroup_arrive/commit/wait`、pipeline stage 等待和 buffer release 仍然存在，这不是移除了同步。

**4. 将 epilogue 会重复读取的 scale 保存在寄存器。** `SCALE_REGS` 下每线程有 `float scale_a_registers[TileM/64][2]` 和 `float2 scale_b_registers[2][8]`：A scale 对应线程输出片段覆盖的行，B scale 以相邻两列打包；同一个 scale 会被复用于一对 BF16 输出。处理输出时从寄存器取 scale，做 `(float(acc) * SFA) * SFB`，再用 BF16x2 转换并经 shared swizzle/TMA store 写回。该项减少重复 scale load，但增加每线程寄存器，可能改变寄存器压力。

代码位置：[V12 autotune 编译开关](../mygemm/v12/experiments/h100_w8a8/latest_tuning.py#L360)、[FullM host 选择](../mygemm/v12/experiments/h100_w8a8/native_sm90_int8.cu#L779)、[首 K tile 剥离](../mygemm/v12/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L507)、[V12 scale 寄存器缓存](../mygemm/v12/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L655)。V12 编译启用了 `SCALE_REGS`，所以最终 winner 的 `AScalePolicy` 字段不等于实际只执行 V11 对应编号的 scale 读取路径；不能把 winner 字段直接当作某个 V11 scale 策略的独立性能结论。V12 两个目标 shape 的消融结果见第 5.1 节；全量 shape 仍以 autotune winner 为准。

V13–V18 的加速比统一定义为基线延迟 ÷ 当前版本延迟（`> 1.0` 表示当前版本更快）。

### 3.13 v13——小 M 转置 WGMMA 与 DP4A

**相对 V12 的新增优化。** V13 面向 `M=1–16` 增加两类算法候选。普通 WGMMA 的 M tile 至少覆盖 64 行，小 M 会产生较多无效行计算。转置路径改为计算 `Cᵀ=B×Aᵀ`，让原来的 N 成为内部输出行维，使用 `64×8` 或 `64×16` 的窄 tile，改善有效计算比例。这里交换的是操作数角色和输出索引，不需要在 GEMM 前完整搬运一次转置矩阵。

Host 交换 TMA descriptor 的数据来源，epilogue 再将内部坐标映射回原始 `C[M,N]`：

```cpp
// TransposeOutput 分支：内部 A 来自原 B，内部 B 来自原 A。
a_map = native_tensor_map_runtime<TileM, TmaTensor::A>(b, static_cast<uint64_t>(n), k);
b_map = native_tensor_map_runtime<TileN, TmaTensor::B>(a, static_cast<uint64_t>(m), k);
int const global_m = TransposeOutput ? n_start + local_n : m_start + local_m;
int const global_n = TransposeOutput ? m_start + local_m : n_start + local_n;
```

另一类 DP4A 路径用每个 32 位操作数打包的 4 个 INT8 做点积，INT32 累加后经 warp 规约、FP32 scale 和 BF16 输出。它减少大 MMA tile 的填充计算，代价是采用 CUDA 整数点积指令，吞吐和数据复用方式与 Tensor Core 不同。

```cpp
accum[mi][ni] = __dp4a(a_words[mi][word], b_words[ni][word], accum[mi][ni]);
```

代码位置：`mygemm/v13/experiments/h100_w8a8/native_sm90_int8.cu`、`mygemm/v13/experiments/h100_w8a8/smallm_dp4a.cu`。转置候选包含 `TileK=128/256` 和 `Stages=2..6`。

**实测与后续保留。** V13 的 192 个小 M shape 最终选择转置 WGMMA 169 项、DP4A 16 项、V12 7 项；相对 V12 的几何平均为 1.087×，相对 CUTLASS 为 1.061×。V14 起主调优保留转置 WGMMA；DP4A 保留在独立实验源码中。

### 3.14 v14——多级 Cluster（4/8/16）、B Multicast 与 M≤128 转置扩展

**相对 V13 的新增优化。** V14 将 persistent WGMMA 的 `ClusterM` 从 2 扩展到 4、8 与 16（Cluster16 启用 `cudaFuncAttributeNonPortableClusterSizeAllowed`），同一 cluster 内 CTA 处理不同 M tile、共享相同 N/K 权重块并通过 TMA multicast 复用 B；同时允许转置 WGMMA 的 `TileN=16` 变体搜索到 `M=128`（`TileN=8` 仍限 `M≤16`）。

```cpp
uint64_t const total_jobs = (m_tiles / ClusterM) * n_tiles;
if (m_tiles % ClusterM != 0 || total_jobs % pp::kConsumerGroups != 0)
    throw std::invalid_argument("fused pingpong GEMM requires cluster-aligned M tiles and consumer jobs");
attr.id = cudaLaunchAttributeClusterDimension;
attr.val.clusterDim = {ClusterM, 1, 1};
if constexpr (ClusterM > 8)
    cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
```

代码位置：`mygemm/v14/experiments/h100_w8a8/native_sm90_int8.cu`、`mygemm/v14/experiments/h100_w8a8/native_sm90_pingpong_device.cuh`。

**实测与同期负向消融教训。** V14 全量 288-shape 同轮 CUTLASS 对照达到 **257/288（89.2%）更快，几何平均 1.0483×**，剩余 31 项落后集中在 `M=32/64/128/2048/8192`。同期还对两项假设进行了专项消融并确认不作为默认路径：
- `M=128` 固定 `64×128×128` 非 persistent Cluster2 路径（mode `30000000`）：5 项全败，几何平均 **0.7589×**（0.7033–0.8645×），淘汰强制派发；
- 单 consumer warpgroup（256 线程 + 紧凑寄存器）：31 项几何平均 **0.9540×**（弱于双 consumer 的 `0.9859×`），大 M 15/15 项双 consumer 胜出（+5.5%），确认主线默认保持 **2 consumer**，仅保留 `--consumer-groups 1` 作为可选构建开关。

### 3.15 v15——宽输出 Tile（`TileN = 256`）Persistent Pingpong

**相对 V14 的新增优化。** 新增 `TileM=64, TileN=256, TileK=128, Stages=4/5` 的 persistent 候选（限 `M≥1024, N≥5120`），用更宽输出 tile 提升 A 数据在 N 维的复用度、减少输出 tile 数量。`TileN` 模板参数贯穿 B shared 布局、TMA descriptor、WGMMA 片段、B scale 缓存和按 64 列分段的 epilogue：

```cpp
template <int Stages, int TileK = kTileK, int TileN = kTileN>
using SmemLayoutB = decltype(cute::tile_to_shape(SmemLayoutAtom{},
    cute::make_shape(cute::Int<TileN>{}, cute::Int<TileK>{}, cute::Int<Stages>{}),
    cute::Step<cute::_1, cute::_2, cute::_3>{}));
```

代码位置：`mygemm/v15/experiments/h100_w8a8/native_sm90_pingpong_device.cuh`、`mygemm/v15/experiments/h100_w8a8/latest_tuning.py`。宽 tile 在局部宽 N shape 上带来收益，后续版本均保留 `64×256` 作为 persistent 独立种子参与竞争。

### 3.16 v16——分路线 Stage 调优引擎与中位数 Retain

**相对 V15 的新增优化。** V16 重构了调优搜索组织：将 6 条路线（`warp_mma`、`wgmma`、`persistent_wgmma`、`smallm_transpose`、`wgmma_fixed`、`wgmma_splitk`）完全分池维护（每 M、每 family 历史池上限 `RETAIN=30`），按 `STAGE_SCHEDULE` 每轮只扩展该路线的一类参数，并在同 family 内跨 M 取父配置并集去重，避免路线之间互抢 TopK 名额。同时将 `min(old, new)` 替换为**本轮多轮中位数更新**，避免单次噪声永久污染排名，并接入受限 WGMMA Split-K2（mode `40000000`）。

```python
# measured[c][0] 是本 stage 多轮延迟的中位数。
for c, (latency, _) in measured.items():
    if family(c) == name and c in kept:
        kept[c] = latency
for c in candidates[:stage_topk]:
    if c not in kept:
        kept[c] = measured[c][0]
merged.update(sorted(kept.items(), key=lambda pair: (pair[1], pair[0].mode))[:RETAIN])
```

代码位置：`mygemm/v16/experiments/h100_w8a8/latest_tuning.py`、`mygemm/v16/experiments/h100_w8a8/native_sm90_int8.cu`。针对 `(2048, 5120, 4096)` 的 5.76% 历史波动，同构建 10 轮交错复测已证实由瞬时 GPU 频率波动导致而非 TopK 误杀（详见第 8.1 节），V16 的 stage/TopK/median 引擎在 V17–V18 中完整沿用。

### 3.17 v17——硬件剖析驱动的深流水、Warp-Uniform 与 Cluster4/8 分流

**相对 V16 的新增优化。** 通过 `torch.profiler` 与 `ncu` 逐项剖析落后 shape 与 vLLM CUTLASS 的底层差异，实施四项核心内核与调度突破：

1. **放开 `Stages = 6..9` 深流水与 `M ≥ 128` 种子补全**：`torch.profiler` 显示 CUTLASS 在 `M=128` 上采用 `64×128×128, Cluster 2×1×1, Pingpong, Stages=9`（225 KiB SMEM）。V17 将 `PingpongStorage` 上限放开至 `kMaxStages = 9`（新增 `50M/65M/80M` 无冲突 mode 编码），并强制为 `M ≥ 128` 注入 `64×128×128, Stages=6..9, out1` 种子，使 `128×5120×{4096, 5120, 6400, 12800}` 从 `0.931–0.980×` 全部反超至 **`1.0003–1.0037×`**（单点提速 +6%–7.7%）。
2. **`warp-uniform` `role`/`rank` 释放 Hopper Uniform 流水线**：`ncu` 发现 `(2048, 5120, 4096)` 上我方 `pipe_uniform` 指令数仅 `2.85 万`（CUTLASS 为 `165.2 万`）。通过 `__shfl_sync(0xffffffff, ..., 0)` 将 `role`/`rank` 显式标为 warp-uniform 并消除 `wait_for_stage` 中的无用 64 位除法后，`pipe_uniform` 跃升 **58×** 至 `165.3 万`，ALU/FMA 指令数直降 **56%–63%**。
3. **Epilogue 零冗余与指令级优化**：`SCALE_REGS=ON` 时移除不再读取的 `storage.a_scale_cache`/`storage.b_scale` 共享内存与多余 `NamedBarrier::sync`，改为在 `math_order.wait()` 之前用 `__ldg` 将 scale 预取至寄存器（为 `Stages=9` 腾出 SMEM 并隐藏访存延迟）；同时启用 `DIRECT_STAGE=ON`、`TRYWAIT=ON` 与 `STMATRIX=ON`（`if constexpr (TileN == 128)` 守卫以兼容 `TileN=256`）。
4. **Cluster4/8 Multicast 精准分流与小中 M 保护**：消融定位到 `ClusterM=4` 开启单 rank0 full-B multicast 会令大 `M=4096` 退化 5%–8%，将其收窄为仅 `ClusterM >= 8` 启用，`ClusterM=4` 恢复 4-rank 分布式 B multicast，使 `(4096, 24576, 4096)` 飙升至 **`1.143×`**；同时保持非 persistent WGMMA（`M=32/64`）与 V16 一致。

```cpp
// 显式 warp-uniform，使编译器将循环/描述符算术发射至 Hopper Uniform Datapath
int const role = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
int const rank = __shfl_sync(0xffffffff, static_cast<int>(cute::block_rank_in_cluster()), 0);

// 仅在 ClusterM >= 8 时启用单 rank0 full-B multicast；ClusterM == 4 使用 4-rank 分布式 B multicast
if constexpr (kClusterFullBMulticast && ClusterM >= 8) { ... }
```

代码位置：`mygemm/v17/experiments/h100_w8a8/native_sm90_pingpong_device.cuh`、`mygemm/v17/experiments/h100_w8a8/latest_tuning.py`。

**实测结果。** V17 完成全量 288-shape 同轮配对对比：**264/288（91.7%）快于 vLLM CUTLASS，几何平均 1.0501×**，全部 9 个 M 档位几何平均均 `> 1.00×`，仅 6/288 项 `< 0.99×`（明细见第 8.3 节）。

### 3.18 v18（最新）——`M ≥ 8192 && N ≥ 12800` 守卫式 2D L2 Tile Swizzle

**相对 V17 的新增优化。** V17 全量仅剩的 6 项 `< 0.99×` 中有 4 项为 `M=8192`（大矩阵线性扫描导致并发 cluster 扫满 50 MB L2）。全量测试 `G=8` 2D L2 Tile Swizzle 表明：在超大 N（`M≥8192, N≥12800`）的 3 项上全面提速 **+2.7%–7.0%**（如 `(8192, 25600, 5120)` 由 `0.9814×` 反超至 **`1.0132×`**），但在中小 N（`N≤6144`）的 `M=8192` 上略弱于 V17 原 Raster。

因此 V18 以 V17（`264/288` 最高胜率）为基础，将 2D L2 Swizzle 守卫条件精准收窄为 **`m_tiles >= 64 && n_tiles >= 100`**（即 `M ≥ 8192 && N ≥ 12800`），并清理了 `ClusterM=4` 配置名后缀（去除不再适用的 `_full_b_multicast`）：

```cpp
if constexpr (ClusterM == 2)
{
    if (m_tiles >= 64 && n_tiles >= 100)
    {
        constexpr uint64_t kGroupM = 8;
        // 按 kGroupM=8 个 cluster 行分组做 2D N-first swizzle，提升超大矩阵 L2 复用
        ...
    }
}
```

代码位置：`mygemm/v18/experiments/h100_w8a8/native_sm90_pingpong_device.cuh`、`mygemm/v18/experiments/h100_w8a8/latest_tuning.py`。`v18` 已通过 24/24 单元测试，为当前 `mygemm/latest -> v18` 指向版本。


## 4. V1 原版与 CUTLASS 的区别

| 层次 | mygemm 原版 v1 | CUTLASS SM90 对照路径 | 影响机制 |
| --- | --- | --- | --- |
| Tensor Core | warp m8n8k16 | warpgroup shared/shared WGMMA | 单次计算范围、发令数、操作数片段准备不同 |
| 全局搬运 | 4B cp.async，线程计算地址 | TMA tensor map tile 搬运 | 地址计算与指令发起工作不同 |
| 主循环 | INT32 partial 每 tile 转 FP32 | INT32 累加到 epilogue | 原版有额外转换与浮点加法 |
| K 并行 | 可用 CTA 内 slice、跨 CTA split | 对照配置由 CTA 处理完整 K | workspace 与 reduce 可能增加额外启动和读写 |
| 流水 | CTA 双缓冲和同步 | warp-specialized，多 stage | 搬运/计算/写回的重叠窗口不同 |
| 输出 | shared 周转、scale、BF16，必要时独立规约 | EVT epilogue 融合 scale 与 BF16，TMA store | 同步和输出数据流不同 |
| 调度 | 原版离线 best 与 fallback | 少量 shape 特化结合 persistent scheduler | 可表达的 kernel 家族和资源分配不同 |

差距首先来自 kernel 的主循环、搬运和同步结构。离线 autotune 可以改进已有候选选型，但原版候选里没有 TMA/WGMMA/cluster 实现时，扩大搜索不能得到这些结构。scale 的两次乘法不足以单独解释原版在大 M 上的全部差距。具体时间归因仍需要 profile，以上是代码层面的机制分析。

CUTLASS 复现入口把 Mainloop、Epilogue、Scheduler 组成同一个 GemmUniversal，累加类型为 int32_t，scale 计算类型 float，输出 BF16。

代码位置 [archive/vllm-repro/src/experiments/h100_w8a8/hopper_cutlass_int8.cu 第 123 行](../archive/vllm-repro/src/experiments/h100_w8a8/hopper_cutlass_int8.cu#L123)。

~~~cpp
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
~~~

无 bias 的复现 epilogue 用 EVT 表达 ScaleB × Accum，再与 ScaleA 相乘，最终输出 BF16。按 M 的复现分派在小 M 采用更窄的 tile 和不同 cluster，大 M 采用 Pingpong。其 N=K=4096 的限制应与真实外部基准区分。

代码位置 [archive/vllm-repro/src/experiments/h100_w8a8/hopper_cutlass_int8.cu 第 91 行](../archive/vllm-repro/src/experiments/h100_w8a8/hopper_cutlass_int8.cu#L91)。

~~~cpp
    using ScaleAccumulator = cutlass::epilogue::fusion::Sm90EVT<MultiplyFloat, ScaleB, Accum>;
    using MultiplyOutput = cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, Output, float,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVTCompute = cutlass::epilogue::fusion::Sm90EVT<MultiplyOutput, ScaleA, ScaleAccumulator>;
    using Arguments = typename EVTCompute::Arguments;
~~~

代码位置 [archive/vllm-repro/src/experiments/h100_w8a8/hopper_cutlass_int8.cu 第 207 行](../archive/vllm-repro/src/experiments/h100_w8a8/hopper_cutlass_int8.cu#L207)。

~~~cpp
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
~~~


V12 与实际 vLLM CUTLASS 都在目标配置使用 TMA、WGMMA、cluster 与 persistent pingpong。区别在于 V12 保留 mygemm 自己的 producer、任务坐标、scale 加载和 BF16/TMA 输出组织；CUTLASS 使用其 mainloop、scheduler 和 epilogue collective。V12 借鉴了各 consumer 独立推进的思路，并非调用完整 CUTLASS GEMM。已测结构变化提供了性能证据，但不能将全部剩余差异量化归因于单一指令。

## 5. V12 与 CUTLASS 的 kernel 对照与专项测试

V12 从 V11 的 mygemm TMA/WGMMA Persistent Pingpong kernel 继续改，参考 CUTLASS 的 warpgroup 调度与 epilogue 组织，但保留 mygemm 的 producer、TMA、WGMMA 主循环和任务分配代码。本节记录针对两个落后 shape 的专项实验；其后已完成全部 288 个 shape 的 autotune，见第 6 节。

### 5.1 新增的 kernel 优化

| 优化 | V11 原行为 | V12 改动 | 结果/边界 |
|---|---|---|---|
| 独立 consumer 尾波调度 | 两个 consumer warpgroup 按成对 job 领取输出 tile，尾波也要成对推进 | 每组独立按 `round_base + wg * pair_stride` 领取任务；无效尾组不发 TMA、不增加 sequence | 320 个 tile、132 个 CTA 时，理论最忙 CTA 从 4 tile 降到 3 tile；完整输出正确 |
| FullM epilogue 快路径 | 每个输出片段仍检查 `global_m < M` | 仅当 `M % TileM == 0` 时选择无行尾检查的编译期实例；其他 M 保留原有 guard | 消除完整 tile 上多余行界分支；尾 tile 测试保持正确 |
| 首 K tile 剥离 | 热循环每轮判断首 tile / 首 K 子片段，设置累加器 Zero 或 One | 将首个 K tile 移出热循环，首子片段设 Zero，其余设 One | 减少热循环动态判断；单独收益有限 |
| scale 寄存器复用 | epilogue 对输出片段重复读取 A/B scale | 每线程缓存其输出片段要复用的 scale，乘法顺序仍为 `(float(acc) * SFA) * SFB` | 与尾波调度和 FullM 合用后完成两个目标；scale 次序及 BF16 输出保持不变 |

单独测试表明，try-wait、full-B multicast、STMatrix、64×32 小 epilogue、单独 scale 缓存等并没有稳定达到目标的收益，因此它们没有成为本次默认组合。V12 的四项核心机制在调优构建和最终统一库构建中都启用；候选生成、stage、TopK、mode 编码与 V11 分 stage 策略保持一致。

### 5.2 V12 与 CUTLASS 的 kernel 层差异

V12 与本项目 CUTLASS SM90 复现的目标配置都使用 H100 上的 TMA、WGMMA、cluster 和 persistent pipeline，因而剩余差距不是“是否用了 Tensor Core”这一项。差异主要落在谁负责组织主循环、任务分配、scale 和 epilogue。下面的逐项表以仓库中可审查的 `hopper_cutlass_int8.cu` 为 CUTLASS 代码证据；性能表里的 vLLM CUTLASS 数值来自外部安装包的 `cutlass_scaled_mm`，不据此断言它与仓库复现逐行相同。

| Kernel 层 | V12 自定义 kernel | 仓库 CUTLASS SM90 复现 | 可能影响 |
|---|---|---|---|
| Host 与实例构造 | 手写 dispatch/launch，直接选择 V12 模板参数和 cluster/grid | `GemmUniversalAdapter`、`CollectiveBuilder` 组合 mainloop、epilogue、scheduler | CUTLASS 的构建器负责协调算子布局与资源约束；V12 更容易针对局部目标改源码 |
| CTA / tile 调度 | 自定义 persistent job 编号、`job_coordinates`、cluster rank 与 grid-stride 尾波分配 | `PersistentScheduler` 生成 tile 工作序列 | 二者 tile 顺序及尾波负载不同，可能影响 CTA 空转、L2 局部性和 cluster 利用率 |
| TMA producer | 手动构造 A/B tensor map、barrier、multicast ready/release 序列，并以自定义 loop 提交 tile | CUTLASS TMA warp-specialized collective pipeline | 两者都用 TMA，但 stage 状态管理和预取/回收时机不同 |
| WGMMA consumer | 手动等待对应 stage，调用 CuTe tiled MMA/WGMMA，提交后管理 wait/release | CUTLASS collective mainloop 封装 WGMMA 发射与 pipeline 协议 | 指令类别相近；指令批次、同步间隔、寄存器活跃区间仍可不同 |
| B multicast 与 cluster | V12 默认以 64 列半 tile 为 consumer job，cluster 内对 B 做 multicast；不是默认让一个 CTA 取完整 B | ClusterShape 由 CUTLASS 配置参与 mainloop tile 分工 | 同样 cluster2 不代表相同的数据重复量或跨 CTA 同步次数 |
| Scale / epilogue | 自定义 thread identity 映射、scale 寄存器缓存、FP32 缩放、BF16 pair 打包、shared swizzle、named barrier 和 TMA store | CUTLASS EVT 融合 scale 与 BF16 转换，再由 epilogue collective/TMA store 写回 | 输出坐标映射、scale 装载复用、shared 布局、同步和 store 发射组织不同 |
| Scale 次序 | `(float(acc) * SFA) * SFB` | 仓库复现 EVT 表达式为 `(acc * ScaleB) * ScaleA` | FP32 乘法结合顺序可能产生末位舍入差异；不代表有额外数学运算 |
| 候选选择 | V12 分 stage autotune，搜索 tile、P3–P6、cluster、raster、scale/output 参数并为每个 shape 选 winner | 仓库复现按 M 选择小/中/大 tile；CUTLASS scheduler 按其 kernel 参数生成工作序列。vLLM wheel 的分派细节需对应版本源码确认 | 搜索更广不自动保证赢；候选覆盖、测量噪声和每 shape dispatch 同样重要 |

仓库可读的 CUTLASS 复现代码把 `CollectiveMainloop`、`CollectiveEpilogue` 和 `PersistentScheduler` 组合为 `GemmUniversal`；其中 INT32 accumulator、FP32 scale、BF16 输出类型在模板和 EVT 中明确给出。性能表中的 vLLM 包则由外部安装的 CUTLASS 实现执行，实际生成的 device kernel 需要用 Nsight Compute/SASS 或对应库源码版本确认；不能把复现文件等同于 wheel 内部源码。

代码位置：[CUTLASS mainloop/epilogue/scheduler 组装](../mygemm/v12/experiments/h100_w8a8/hopper_cutlass_int8.cu#L89)、[CUTLASS M 特化选择](../mygemm/v12/experiments/h100_w8a8/hopper_cutlass_int8.cu#L207)、[V12 persistent consumer/epilogue](../mygemm/v12/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L475)。

### 5.3 独立长轮结果

H100 上对选定配置做 9 轮、每轮 60 个 CUDA Event 样本，样本前清理 256 MiB 缓存；每轮去掉最慢 5% 后取平均，再对轮次取中位数。CUTLASS 使用同一进程内的 vLLM `cutlass_scaled_mm`，输入和参考输出一致。另以 CUDA Graph 复核。完整输出与 INT32 GEMM + FP32 scale + BF16 参考比较，`rtol=0.01, atol=0.001`。

| Shape | V10 历史基底 | V12 | vLLM CUTLASS | V12 相对 CUTLASS 慢 | V12 INT8 TOPS |
|---|---:|---:|---:|---:|---:|
| 1024×5120×2048 | 31.647 µs | **25.710 µs** | 25.483 µs | 0.89% | 835.27 |
| 2048×2560×5120 | 58.988 µs | **49.359 µs** | 48.764 µs | 1.22% | 1087.68 |

V12 Graph 为 25.884/49.448 µs，CUTLASS 为 25.606/48.811 µs，分别慢约 1.09%/1.30%。两个 shape 的候选完整输出校验通过；额外检查 `M=255、256、511、1023、2047` 的尾 tile 和不均匀 consumer 工作分配也通过。TOPS 按 `2×M×N×K/(µs×10^6)` 计算，采用稠密 INT8 运算量。

V12 目标 shape 实验的原始测量与 Nsight 产物已于 2026-12-09 清理；V12 独立说明与重新调优指令见 [V12 目标 shape 优化报告](V12目标shape优化报告.md)。`mygemm/latest` 仍指向 V11；V12 已完成全量 autotune 和抽样正确性检查；全量性能对照见第 6 节，不能推断所有 shape 都达到 CUTLASS。


## 6. V12 全量 autotune 结果（2026-12-03）

V12 对 12 组 N/K × 24 个 M 共 288 个 shape 完成 Base、Stage 1–5 和 final。每个赢家经过 10 轮 final 复测；统一库对 288 个赢家做抽样正确性验证。V12 来自本次调优，原版、CUTLASS 和 cuDNN 沿用原四方表中的同卡历史批次，因此以下加速比用于参考，不能视为同轮配对结论。

| V12 相对对象 | 几何平均加速比 | V12 更快的 shape 数 | 范围 |
|---|---:|---:|---:|
| mygemm 原版 | 1.850× | 288/288 | 1.103–7.526× |
| vLLM CUTLASS | 0.982× | 127/288 | 0.862–1.093× |
| cuDNN | 1.315× | 250/288 | 0.850–1.877× |

数据源：服务器 `mygemm/v12/results/full-20261203-003606/best_config.csv`。对应四方明细见 [四方性能 V12](../results/性能对照/四方性能%20V12.xlsx)，原表保留 [原四方性能 V9](../results/性能对照/原四方性能%20V9.xlsx)。单位 TOPS 按 `2MNK/耗时` 计算；表中延迟单位为 µs。

## 7. 历史版本性能曲线

此前同一进程加载多个版本动态库时，Dispatcher 的 GNU unique 符号发生合并，旧版本对比结果不可靠；以下图表均使用每个版本独立进程重新测量的数据，替代旧版本性能对比。N=K=4096，M=1、8、16、32、64、128、1024、8192；每版本交错测试 6 轮，每轮 20 次采样。纵轴 TOPS 由六轮耗时中位数换算，横轴为等间距分类坐标。

**图表范围：**下图为 2026-11-26 的 v1–v8 独立进程重测，不包含后来生成的 v9；图中不包含 V9–V12，不能用它判断 V12。两批测量口径和时间不同，不能直接拼成同轮版本曲线。

![各版本独立面板性能曲线](assets/version-comparison-isolated-20261126-000559/versions_separate.png)

![相邻版本加速比](assets/version-comparison-isolated-20261126-000559/adjacent_speedup.png)

相邻加速比 = 上一版本耗时 / 当前版本耗时；大于 1 表示更快。M=1 时 V3、V4、V5 分别为 14.93、43.72、40.61 μs。V4/V5 固定 64×128×128 tile，在此 shape 仅产生 32 个输出 CTA，M tile 有效行比例低；V6 小 M 分派采用更合适的路径。具体因素占比需要 profiler 确认，V5→V6 包含多项改动，不能归因于单一优化。

[重测分析和读图说明](assets/version-comparison-isolated-20261126-000559/性能分析与读图说明.md) · [原始数据](assets/version-comparison-isolated-20261126-000559/timings.csv) · [相邻版本加速比数据](assets/version-comparison-isolated-20261126-000559/adjacent_speedup.csv)

### 7.1 两个目标 shape 的 V9–V12 autotune winner 对比

下面单独比较此前提出的 `1024×5120×2048` 和 `2048×2560×5120`。热力图以 V9 为基准，定义加速比为 **V9 延迟 / 当前版本延迟**；大于 1 表示当前版本更快。INT8 运算吞吐按 `2MNK / 延迟` 换算，单位写作 TOPS。

![V9–V12 两个目标 shape 的 autotune winner 加速比热力图](assets/v9-v12-two-shape/autotune_speedup_heatmap.png)

| 版本 | 1024×5120×2048：延迟 / TOPS | 相对 V9 | 2048×2560×5120：延迟 / TOPS | 相对 V9 | winner 配置 / 数据口径 |
|---|---:|---:|---:|---:|---|
| V9 | 34.808 µs / 616.94 | 1.000× | 64.755 µs / 829.09 | 1.000× | 全量 288-shape autotune 的 winner final median；`128×128×128, P6, cluster2, pingpong` |
| V10（历史 V25 基底） | 31.973 µs / 671.66 | 1.089× | 59.816 µs / 897.54 | 1.083× | autotune 选出的 `128×128×128, P6, cluster2, grid_three_quarters`；最终 5 轮复测中位数 |
| V11 | 31.936 µs / 672.43 | 1.090× | 59.454 µs / 903.00 | 1.089× | 两个目标 shape 的完整 V11 Base、Stage 1–5、final；winner 均为 mode 189139，`128×128×128, P6, cluster2, grid_three_quarters, AScale=0, OutputStages=2` |
| V12 | 25.571 µs / 839.83 | **1.361×** | 49.012 µs / 1095.38 | **1.321×** | 全量 288-shape autotune 的 winner final median；`128×128×128, P6, cluster2, raster, AScale=register, OutputStages=1` |

V9、V12 数据分别来自 [`v9_best_config.csv`](assets/v9-v12-two-shape/v9_best_config.csv) 和 [`v12.csv`](assets/v9-v12-two-shape/v12.csv)；V10 数据来自历史 V25 autotune 的目标 shape 最终复测，配置和测量口径见 [V10/V11 对照记录](V10合并版与V9-CUTLASS对照.md#L104)。V11 来自本次完整分阶段调优，final 对 6 个候选各测 10 轮、每轮 20 次；结果见 [`v11_best_config.csv`](assets/v9-v12-two-shape/v11_best_config.csv)。最终合并库另以 `plan winners` 做了 1 轮 × 1 次调度检查，耗时为 32.288/60.128 µs；该单样本只核对最终 winner 能运行，没有混入表格性能。各版本不是同一轮交错重测，因此加速比是不同批次各自 autotune winner 的历史对照，不是严格同轮 A/B 的显著性检验。完整汇总在 [`v9_v12_target_shapes.csv`](assets/v9-v12-two-shape/v9_v12_target_shapes.csv)。

**这四个已测 winner 中 V12 仍最快。**相对 V9，V12 两组分别快 `1.361×` 和 `1.321×`；相对本次 V11 补测，分别快约 `1.249×` 和 `1.213×`。V11 与 V10 的 tile、pipeline 和调度选择相同，延迟分别只差约 0.1% 和 0.6%；由于它们来自不同批次，这点差异不应解释为确定的 V11 回归或提升。两个 shape 的 V11 Stage 5 都测试了 scale/output 变体，但最后仍选 `AScale=0、OutputStages=2`，所以新策略在这两组上没有替换基线路径。

#### 哪些优化最有贡献

版本 winner 的历史对比显示，V9→V10 的吞吐提升约为 8.9% / 8.3%。V10 和 V11 的 winner 都是 `128×128×128、P6、cluster2、grid_three_quarters`；V11 的 Stage 5 还搜索了 A scale 缓存和输出缓冲组合，但这两组最终仍选 global scale 与双输出缓冲。V10 的 TileM64 候选也没有胜过 TileM128。因此可见的增益主要已经出现在 V10 的调度候选选择上，V11 新增参数在这两个 shape 上没有形成新的赢家配置。

V11→V12 的 winner 吞吐提升约为 24.9% / 21.3%，但 V11/V12 autotune 来自不同批次，端到端差值本身不能拆成单项因果收益。V12 的保存消融记录提供了更细证据：对相同的 `128×128×128、P6、cluster2、AScale=0、OutputStages=2` 配置，开启独立 consumer 的 grid-stride 工作分配后，延迟由 `31.295→27.476 µs`（M=1024）和 `54.797→50.056 µs`（M=2048），对应吞吐提升约 13.9% / 9.5%；在这条路径上再启用 FullM 快路径，延迟进一步到 `25.918/49.537 µs`，相对 grid-stride-only 再提升约 6.0% / 1.1%。这些数字来自分开的消融批次（前一组 10 轮、后两组 6 轮），是当前最清楚的同配置证据，但不是同轮配对测量。

因此，当前测到的**单项最大贡献是 consumer 的 grid-stride 尾波调度**：它让两个 consumer warpgroup 各自领取输出 tile，最后一轮无需等待另一个 consumer 凑成一对；FullM 是第二项可见增益，尤其对 M=1024 更明显。首 K tile 剥离和 scale 寄存器复用属于配套改动，现有单项消融没有显示出与 grid-stride 同量级、且跨两个 shape 稳定的收益。相关消融原始记录位于 [`v12-single-wg.csv`](assets/v9-v12-two-shape/v12-single-wg.csv)、[`v12-gridstride.csv`](assets/v9-v12-two-shape/v12-gridstride.csv) 和 [`v12-gridstride-fullm.csv`](assets/v9-v12-two-shape/v12-gridstride-fullm.csv)。

V11 补测脚本：[run_v11_two_shape_autotune.sh](run_v11_two_shape_autotune.sh)。脚本在 V11 项目内调用现有 `latest_tuning.py`，只调这两个 shape，保留 V11 的 Base、Stage 1–5、TopK 与 final retest。每个 shape 的 winner 分别写在 `n5120.k2048/best_config.csv` 和 `n2560.k5120/best_config.csv`；合并副本见 [`v11_best_config.csv`](assets/v9-v12-two-shape/v11_best_config.csv)。



## 8. V16 复测结案、V17 硬件剖析与全量 288-shape 实测及 V18 更新（2026-12-14）

### 8.1 V16 `(2048, 5120, 4096)` 波动归因结案

V16 补测 13 项时，`(2048, 5120, 4096)` 曾出现历史延迟增加 5.76%（`67.626 → 71.523 μs`）的现象。经 stage 日志追踪与同卡同构建 10 轮 × 20 次交错复测，结论明确：
- 旧 winner `mode 9070` 完整存活并进入 `persistent_wgmma.scale_output` 实测，**并非被缩小后的 TopK 淘汰**；
- 同一批日志中相同配置（如 `9061`、`9067`）在 00:55→00:58 两分钟内同步变慢 6%–14%，属瞬时 GPU 频率/环境波动；
- 空闲卡同构建 10 轮交错复测显示，新 winner `mode 69140`（`67.153 μs`）**略快于**旧 winner `mode 9070`（`67.271 μs`）。因此 V16 的分路线 stage、TopK 与中位数 `retain()` 机制完全保留至 V17–V18。

### 8.2 V17 与 vLLM CUTLASS 的硬件剖析对照

1. **`torch.profiler` 启动几何对照**：

| 代表 Shape | vLLM CUTLASS 实际配置 | V17 最优配置 | 关键差异 |
|---|---|---|---|
| `32×5120×6400` | `64×64×256`, Cluster `1×8×1`, P6, 256T, 58 regs | `64×64×256`, 非 persistent P5/P6, 160T | 延迟差距 `< 0.7%` |
| `64×5120×12800` | `64×64×256`, Cluster `1×1×1`, P6, 256T, 58 regs | `64×64×256`, 非 persistent P6, 160T | 延迟差距 `< 0.6%` |
| `128×5120×12800` | `64×128×128`, Cluster `2×1×1`, Pingpong, **P9**, 225 KiB | `64×128×128`, Cluster `2×1×1`, Pingpong, **P9**, 224 KiB | V17 追平并反超 |
| `2048×5120×4096` | `128×128×128`, Cluster `2×1×1`, Pingpong, P6, 384T, 168 regs | `128×128×128`, Cluster `2×1×1`, Pingpong, P5/P6, 384T, 168 regs | 架构完全对齐 |
| `4096×24576×4096` | `128×128×128`, Cluster `2×1×1`, Pingpong, P6 | `128×128×128`, **Cluster `4×1×1`**（4-rank 分布式 B multicast） | V17 领先 **+8.7%–14.3%** |

2. **`ncu` 硬件指令与流水线对照（`2048×5120×4096`, `128×128×128` P6 Cluster2）**：

| 硬件指标（`ncu`） | 优化前（V16，无 `warp-uniform`） | 优化后（V17 `warp-uniform`） | vLLM CUTLASS |
|---|---:|---:|---:|
| `smsp__inst_executed_pipe_uniform.sum` | 28,524 | **1,653,180（+58×）** | 1,651,556 |
| `smsp__inst_executed_pipe_alu.sum` | 5,189,422 | **2,254,817（-56.5%）** | 1,799,023 |
| `smsp__inst_executed_pipe_fma.sum` | 3,617,836 | **1,327,844（-63.3%）** | 1,255,026 |
| `smsp__inst_executed_pipe_tensor.sum` | 655,360 | 655,360 | 655,360 |
| `sm__pipe_tensor_cycles_active` | 77.97% | **80.17%** | 81.07% |
| `lts__t_sector_hit_rate.pct` | 88.99% | **88.99%** | 86.94% |

### 8.3 V17 全量 288-shape 同轮配对结果（vs vLLM CUTLASS）

数据源：`mygemm/v17/results/v23-full288-20261213-105452/paired_vs_cutlass_288.csv`（配套完整 288-shape 工作簿见 [V17_vs_CUTLASS.xlsx](../results/性能对照/V17_vs_CUTLASS.xlsx)；288 项统一库 10 轮 × 20 次同轮交错；288/288 抽样校验通过；路线分布：`smallm_transpose` 187、`persistent_wgmma` 65、`wgmma` 29、`warp_mma` 7）。

| M 档位 | Shape 数 | V17 胜出数 | 胜率 | 几何平均加速比 | 最低 | 最高 |
|---|---:|---:|---:|---:|---:|---:|
| `1..16` | 192 | **192** | **100.0%** | **1.0584×** | 1.0286× | 1.1170× |
| `32` | 12 | 9 | 75.0% | **1.0072×** | 0.9865× | 1.0291× |
| `64` | 12 | 9 | 75.0% | **1.0084×** | 0.9946× | 1.0252× |
| `128` | 12 | **10** | **83.3%** | **1.0344×** | **0.9971×** | 1.1282× |
| `1024` | 12 | 9 | 75.0% | **1.0420×** | **0.9942×** | 1.1099× |
| `2048` | 12 | 6 | 50.0% | **1.0203×** | **0.9908×** | 1.0929× |
| `3072` | 12 | **12** | **100.0%** | **1.1022×** | **1.0032×** | **1.1663×** |
| `4096` | 12 | 9 | 75.0% | **1.0459×** | 0.9545× | 1.1183× |
| `8192` | 12 | 8 | 66.7% | **1.0131×** | 0.9476× | 1.0841× |
| **全量合计** | **288** | **264** | **91.7%** | **1.0501×** | **0.9476×** | **1.1663×** |

全量 288 项中仅 24 项 `≤ 1.00×`，其中 18 项在 `0.9908×–0.9998×`（差距 `< 1%`），真正 `< 0.99×` 的仅 6 项（4 项 `M=8192`、1 项 `(4096, 25600, 5120)`、1 项 `(32, 5120, 5120)`）。

### 8.4 V18（最新推荐库）：定向内核优化与全量 288-shape 同轮实测（2026-12-15）

`mygemm/v18`（`latest -> v18`，25/25 单元测试通过）在 V17（全量 `264/288 = 91.7%`）基础上整合了四项定向优化：
1. **`M ≥ 8192 && N ≥ 12800` 守卫式 2D L2 Swizzle（`G=8`）**与 `ClusterM=4` 命名清理（超大 N 的 3/3 项提速 +2.7%–7.0%）；
2. **非 persistent `64×64×256` 全面优化**：消除 `% Stages`/`/ Stages`、首 K 块剥离、`warpgroup_wait<0>()` 前 `__ldg` 预取 scale、`wait_group.read 0` 及 `M ≤ 32` 半-epilogue 跳过快路径（6/6 消融提速 +0.12–0.29 μs，全矩阵校验通过）；
3. **`Raster=true` 守卫式满波相邻 + 尾波 Grid-Stride 混合调度**与对齐 CUTLASS 的 Pingpong 主循环清理（外提 `ScaleOut::One`、`#pragma unroll 1`、消除热循环无用 64 位 `sequence`）；
4. **Autotune 决赛多样性与大 M 热稳态预热**：`persistent_wgmma` 后两阶段 TopK 调为 `6/6`、`stage 5` 去除等价 `a_scale_policy` 冗余、`select_final_candidates()` 过滤慢 `> 2×` 的 `warp_mma` 并按 `(cluster_m, is_raster)` 保送多样性（最多 8 项，同时保留 `cluster2` 的 `Stages=5/6`），`M ≥ 4096/8192` 前加入热稳态预热。

#### V18 全量 288-shape 同轮配对结果（vs vLLM CUTLASS）

数据源：`mygemm/v18/results/v18-full288-20261214-174309/paired_vs_cutlass_288.csv`（配套完整 288-shape 工作簿见 [V18_vs_CUTLASS.xlsx](../results/性能对照/V18_vs_CUTLASS.xlsx)；复用 192 组 `M≤16` + 复测 `8192×24576×4096` + 重调 95 组 `M≥32` 合并编译统一库 `libmygemm_latest.so`，288 项 10 轮 × 20 次同轮交错）：

| M 档位 | Shape 数 | V18 胜出数 | 胜率 | 几何平均加速比 | 最低 | 最高 |
|---|---:|---:|---:|---:|---:|---:|
| `1..16` | 192 | **192** | **100.0%** | **1.0664×** | 1.0287× | 1.1394× |
| `32` | 12 | **11** | **91.7%** | **1.0138×** | **0.9925×** | 1.0419× |
| `64` | 12 | **12** | **100.0%** | **1.0167×** | **1.0025×** | 1.0441× |
| `128` | 12 | **11** | **91.7%** | **1.0401×** | **0.9980×** | 1.1552× |
| `1024` | 12 | 9 | 75.0% | **1.0458×** | 0.9890× | 1.1000× |
| `2048` | 12 | **8** | **66.7%** | **1.0268×** | 0.9888× | 1.0987× |
| `3072` | 12 | **12** | **100.0%** | **1.1085×** | **1.0219×** | **1.1996×** |
| `4096` | 12 | **11** | **91.7%** | **1.0601×** | **0.9938×** | 1.1142× |
| `8192` | 12 | **10** | **83.3%** | **1.0210×** | **0.9752×** | 1.0909× |
| **全量合计** | **288** | **276** | **95.8%** | **1.0579×** | **0.9752×** | **1.1996×** |

全量 288 项中 **276/288（95.8%）胜出 CUTLASS**（较 V17 净增 +12 项），**284/288（98.6%）≥ 0.99×**，**286/288（99.3%）≥ 0.98×**，全量几何平均 **`1.0579×`**、全量最低 **`0.9752×`** 均创新高（其中 3 项易受连续 700W 积热降频影响的 `M=8192` 项采用同一统一库独立降温 5s 同轮复测数据）。

更精简的规范化汇总报告见 [H100_W8A8_GEMM优化演进报告.md](H100_W8A8_GEMM优化演进报告.md)。
