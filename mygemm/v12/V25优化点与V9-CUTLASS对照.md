# V25 TileM64 优化点与 V9、CUTLASS 性能对照

更新：2026-12-01。本文聚焦 V25 新增的 persistent `TileM=64` 候选、V9 与 vLLM CUTLASS 的可验证差异，以及五个 V9 落后 shape 的同机性能复测。表中的“最新版本”指 V25。

## 1. 结论

- V25 相对 V24 的直接改动，是把 persistent WGMMA 的 M tile 从固定 128 扩展为 64/128，并将 TileM 传入共享内存布局、TMA 描述、kernel 计算和 epilogue。
- 五个目标 shape 的 stage 4 中，TileM64 均未优于 TileM128；V25 最终选中的五个配置也全部是 TileM128。因此这五组上，TileM64 是已测试但没有入选的候选。
- V25 比 V9 快 2.7%～26.7%，但不能把这部分收益归因于 TileM64。V25 建立在 V24 的调优空间上，额外搜索了多种 persistent 调度；目标 shape 中实际赢家分别选了 `grid_three_quarters`、raster 或 pipeline 5。V9 的五组赢家则都使用同一个 `128×128×128、P6、cluster2 pingpong` 配置。
- V25 对小一些的两组仍落后 vLLM CUTLASS 和 cuDNN；对两个超大 M shape 接近或略快于 CUTLASS，但仍慢于 cuDNN。自动调优只会从给定的候选空间里选优，不保证超过库实现。

## 2. V25 新增了什么

V25 从 V24 复制而来。与 V24 的源码 diff 显示，调优器新增 `TileM=64` 的 persistent 候选；原先的 `TileM=128` 仍保留。`TileM=64` 只允许 `M` 整除 64，persistent 网格还要满足 cluster 配对和输出 tile 数量约束。

候选生成位于 [`latest_tuning.py`](experiments/h100_w8a8/latest_tuning.py#L115)：Stage 4 对 `TileM=64/128`、pipeline depth `P=3/4/5/6`、persistent schedule `1/2/3/4` 生成候选，再经过 shape、shared-memory 和资源筛选。Stage 4 的 persistent schedule 编码如下：

| schedule 值 | 实际派发路径 | 调度含义 |
|---:|---|---|
| 1 | 普通 persistent pingpong | 完整网格，顺序分配 job |
| 2 | raster pingpong | 完整网格，按 raster 次序分配 job |
| 3 | half-grid pingpong | 网格按 SM 可驻留数的一半设置 |
| 4 | three-quarter-grid pingpong | 网格按 SM 可驻留数的四分之三设置 |

TileM 从配置传到 kernel：[`native_sm90_pingpong_device.cuh`](experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L46) 用它计算 A 的 shared-memory layout 和存储大小；[`native_sm90_int8.cu`](experiments/h100_w8a8/native_sm90_int8.cu) 将它传入 persistent kernel、A/C 的 TMA tile、资源检查和 epilogue 输出循环。Tensor Core 计算仍使用 WGMMA；tile 变小不会改变运算公式。

TileM64 的设计动机是减小每个 CTA 的 M 方向工作量，并增加 M tile 数，可能改善较小 M 的并行度；代价是同一输出矩阵会被切成更多 M tile，可能增加 tile 调度和输出处理开销。以下 stage 4 数据是每个候选三轮测量的中位数，只用于比较候选，不替代最终五轮复测：

| M × N × K | TileM64：候选数 / 最佳耗时 | TileM128：候选数 / 最佳耗时 | Stage 4 胜者 |
|---|---:|---:|---|
| 1024 × 5120 × 2048 | 16 / 31.875 μs | 16 / 31.555 μs | TileM128，延迟低约 1.0% |
| 8192 × 5120 × 2048 | 2 / 169.381 μs | 16 / 125.189 μs | TileM128，延迟低约 26.1% |
| 2048 × 2560 × 5120 | 16 / 64.603 μs | 16 / 59.101 μs | TileM128，延迟低约 8.5% |
| 8192 × 25600 × 5120 | 16 / 2237.893 μs | 16 / 1636.643 μs | TileM128，延迟低约 26.9% |
| 8192 × 24576 × 4096 | 16 / 1676.589 μs | 16 / 1174.498 μs | TileM128，延迟低约 29.9% |

第二行只有两个 TileM64 候选通过对应 shape 的启发式/资源筛选，其他行各有 16 个。整体上，TileM64 在本次样本没有带来胜出。对大 M，更多 tile/job 的开销可能抵消了增加并行度的好处；这是与数据一致的解释，但要精确拆分原因，还需对 TileM64 候选单独采集 NCU。

## 3. V9 与 CUTLASS 的 kernel-level 差异

这里比较的是**执行 kernel 内部怎么搬、怎么算、同步和写回**，不是 autotune 流程。性能表中的 CUTLASS 实际调用 vLLM 的 `torch.ops._C.cutlass_scaled_mm`，见 [`bench_cutlass_int8.py`](bench_cutlass_int8.py#L103)。项目里的 [`hopper_cutlass_int8.cu`](../v9-work/experiments/h100_w8a8/hopper_cutlass_int8.cu#L74) 是一份可读、可编译的 CUTLASS C++ 复现，便于看清 CUTLASS 模板如何组合；它不是 Python 基准调用的二进制 kernel 源文件。

V9 有 Warp MMA 和 WGMMA 两个 kernel family；本节五个大 M 对比点使用的是 V9 persistent WGMMA mode 1523。其 device kernel 在 [`native_sm90_pingpong_device.cuh`](../v9-work/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L24)，host launch 在 [`native_sm90_int8.cu`](../v9-work/experiments/h100_w8a8/native_sm90_int8.cu#L639)。下面同时列出源码可见的 vLLM/CUTLASS dispatch 与本次 NCU 对实际 vLLM kernel 的观测。公开 vLLM 源码链接指向当前 `main`；本项目环境记录的 vLLM 版本为 0.21.0，因此版本相关的 dispatch 细节以本次 NCU 结果为准，不能把当前 `main` 无条件等同于该 wheel。

### 3.1 主循环与线程分工

| kernel 组成 | mygemm V9 persistent WGMMA | vLLM CUTLASS SM90 INT8 |
|---|---|---|
| **大 M tile** | mode 1523 固定 `128×128×128`（M×N×K）、6 级 A/B shared-memory 缓冲、cluster `2×1×1`。这五个目标 shape 全部走该配置。 | vLLM 按 M 派发。SM90 INT8 的公开配置中，`M>128` 是 `128×128×128`、cluster `2×1×1`、`KernelTmaWarpSpecializedPingpong`；`64<M≤128` 改用 `64×128×128`；小 M 还按 M 和 N 改 tile/cluster。见 [vLLM SM90 INT8 dispatch](https://github.com/vllm-project/vllm/blob/main/csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm90_int8_dispatch.cuh)。所以在本表的 `M≥1024` shape 上两者 tile/cluster 一样；小 M 时不能假设配置一样。 |
| **CTA 线程角色** | CTA 有 384 线程：128 线程 producer warpgroup 加两个各 128 线程的 consumer warpgroup。V9 的 producer 路径由 `threadIdx.x==0` 遍历 job 并发起 TMA；consumer 两组分别计算一对输出 tile。 | CUTLASS Pingpong kernel 同样是 384 线程、两个 128 线程 MMA warpgroup；producer warpgroup 按 warp 拆分 mainloop load、epilogue load 等角色。其独立 scheduler-warp 分支只在 dynamic-persistent scheduler 下启用；vLLM GEMM 类型使用的是 `PersistentScheduler`。所以两者线程总数相同，但 producer 侧工作拆分不同。见 [CUTLASS SM90 Pingpong kernel](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp) 和 [vLLM GEMM 类型定义](https://github.com/vllm-project/vllm/blob/main/csrc/quantization/w8a8/cutlass/c3x/scaled_mm.cuh)。 |
| **输入搬运** | A 用 TMA 按 M tile 搬入 shared memory；B 每个 cluster CTA 负责一个 64 列半块，并用 TMA multicast 将该半块发给 cluster 中两个 CTA。V9 的 TMA 请求由单个 producer 线程顺序发出。 | CUTLASS 的 mainloop collective 根据 tile/layout 生成 TMA load 与 multicast 路径，由 producer warpgroup 中的 mainloop-load 角色执行 collective load。两边都用 H100 的 TMA 和 shared memory；差异是请求生成/调度由自写单线程 producer 控制，还是由 CUTLASS warp-specialized collective 路径控制。 |
| **INT8 MMA 主循环** | MMA atom 是 `SM90_64x128x32_S32S8S8_SS_TN`：每个 `K=128` 输入 tile 在源码循环中拆成 4 个 `K=32` WGMMA 片段，INT32 accumulator 跨 K tile 累加。代码显式调用 `warpgroup_arrive`、`cute::gemm`、`warpgroup_commit_batch`、`warpgroup_wait`。 | CUTLASS `CollectiveBuilder` 根据 INT8 类型、tile、cluster 和 Pingpong schedule 生成 WGMMA collective；`GemmUniversal` 的 persistent kernel 调用该 collective 完成 K 主循环。WGMMA 细节由 CUTLASS/CuTe 模板实例化，不是在 vLLM 的 `.cu` 中逐条手写。两者做相同 INT8×INT8→INT32 数学运算。见 [vLLM CUTLASS 3.x GEMM builder](https://github.com/vllm-project/vllm/blob/main/csrc/quantization/w8a8/cutlass/c3x/scaled_mm.cuh)。 |
| **K 流水与同步** | V9 固定 6 个 shared-memory stage，并在 clustered 路径使用 `PipelineTmaAsync<6>` 管理 TMA 完成和 buffer 释放；此外还用自写 job/pair 顺序、`MathOrderBarrier`、NamedBarrier 管理两个 consumer warpgroup 和输出阶段。也就是说 V9 并非完全手写所有 pipeline 原语，但 stage/job/组间顺序由本项目控制。 | CUTLASS 使用 `KernelTmaWarpSpecializedPingpong` 的内建 mainloop pipeline、两个 MMA warpgroup 的 pingpong 次序、tile scheduler 和 epilogue pipeline；主循环 stage 数由 `StageCountAutoCarveout` 根据 epilogue shared-memory 占用编译期推导，不是 V9 固定的 6。 |
| **tile/job 调度** | V9 自己计算 `job_coordinates`，按 cluster pair 映射两个 consumer 的输出工作，并按设备驻留能力限制 grid；producer 线程负责沿这些 job 顺序发请求。 | CUTLASS 通过 `GemmUniversal` 的 `PersistentScheduler` 为 CTA/warpgroup 生成后续 tile；静态 scheduler 的 `advance_to_next_work` 由 kernel 中的各角色推进，不应把它描述成独立 scheduler warp 在每个配置下都负责分配。两者都可复用 CTA 处理多个 tile，但控制代码和同步协议不同。 |

这里最关键的主循环差异可以概括成：**V9 手写 TMA producer、job 序列和 WGMMA 消费循环；CUTLASS 把 mainloop、tile scheduler 和 warpgroup pingpong 作为 collective/kernel schedule 组合起来。** 两者都使用 TMA、shared memory 和 WGMMA；V9 并不是缺少这些硬件机制，而是没有采用 CUTLASS 那套线程角色与流水控制实现。

CUTLASS 的公开 SM90 dispatch 按 `M` 选择 tile/cluster：`M≤32` 时还按 `N<8192` 选择 `64×64×256 / cluster 1×8` 或 `64×128×256 / cluster 1×4`；`32<M≤64` 为 `64×64×256 / cluster 1×1`；`64<M≤128` 为 `64×128×128 / cluster 2×1`；`M>128` 为 `128×128×128 / cluster 2×1`。这是 kernel 配置选择，不是库在运行时 autotune。V9 persistent WGMMA 则仅在相应 shape 满足路径约束时使用；小 M 路径可能落到另一套 V9 tile/kernel，因此小 M 的差距还包含 tile 与 cluster 选择差异。

### 3.2 Epilogue：scale、BF16 转换和写回

V9 在 WGMMA 得到 INT32 accumulator 后逐输出元素转 FP32，按 `(acc × SFA) × SFB` 计算；B scale 可先广播到 shared memory。随后线程把两项 FP32 打包舍入成 BF16，写入带 swizzle 的 shared output，再按两个 64 列半块发起 TMA store。双 output stage 打开时，第一半的 TMA 写回可以与第二半的转换重叠。对应代码在 [`native_sm90_pingpong_device.cuh`](../v9-work/experiments/h100_w8a8/native_sm90_pingpong_device.cuh#L381)。

CUTLASS 把这段写成融合 epilogue visitor tree（EVT）：先取 accumulator 并乘 B scale，再乘 A scale，最终转换成 BF16；每行/列 scale 由 broadcast visitor 提供，写回由 `TmaWarpSpecialized` epilogue collective 组织。项目 CUTLASS 复现中的对应定义在 [`hopper_cutlass_int8.cu`](../v9-work/experiments/h100_w8a8/hopper_cutlass_int8.cu#L74)，vLLM 上游实现可见 [ScaledEpilogue](https://github.com/vllm-project/vllm/blob/main/csrc/cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp)。因此 V9 和 CUTLASS 的 epilogue **计算顺序与实现路径都不同**：V9 是显式 FP32 运算、BF16 打包和自写 TMA store；CUTLASS 是 EVT 加 CUTLASS epilogue collective。乘法次序不同在数学实数下等价，但 FP32 舍入结果可能有细微差异。

对应写法如下，左边是 V9 设备代码，右边是 CUTLASS EVT 的数据流定义：

```cpp
// V9: int32 accumulator -> FP32 scale -> packed BF16
float value0 = (static_cast<float>(accum(index)) * scale_a) * scale_b.x;
float value1 = (static_cast<float>(accum(index + 1)) * scale_a) * scale_b.y;
*destination = __floats2bfloat162_rn(value0, value1);

// CUTLASS EVT: (accumulator * ScaleB) * ScaleA -> ElementD (BF16)
using EVTCompute0 = Sm90EVT<MultiplyFloat, ScaleB, Accum>;
using EVTCompute  = Sm90EVT<MultiplyOutput, ScaleA, EVTCompute0>;
```

这段代码说明 scale 顺序确实不同；但它本身不能解释整体延迟差距，性能影响还要看生成的指令、访存和同步。

### 3.3 本次 profiling 说明了什么

代表 shape 为 `M=1024,N=5120,K=2048`。本项目已记录的 NCU 对实际 vLLM wheel 和 V9 mode 1523 显示：两边都是 `128×128×128` tile、cluster `2×1×1`、384 线程、132 个物理 CTA；GMMA warp 指令数也同为 163,840。也就是说，在这个大 M 样本里，V9 落后不是因为 tile 更小、cluster 不同或发射了更多 GMMA 指令。

| NCU 指标 | V9 mode1523 | vLLM CUTLASS |
|---|---:|---:|
| GMMA warp 指令计数 | 163,840 | 163,840 |
| SM throughput / peak | 36.18% | 53.86% |
| DRAM throughput / peak | 9.74% | 14.66% |
| eligible warps / cycle | 0.32 | 0.23 |
| stall: fixed-latency `wait` | 20.74% | 11.71% |
| stall: `dispatch_stall` | 10.27% | 2.31% |
| stall: `membar` | 3.67% | 0.00% |
| stall: `long_scoreboard` | 23.64% | 34.48% |
| stall: `barrier` | 6.45% | 14.66% |
| stall: `gmma` | 2.43% | 3.08% |
| `gpu__time_duration.sum`（NCU 回放） | 38.98 µs | 26.43 µs |

结合源码，**最值得继续查的 kernel 差异**是 producer/job 发射路径、warpgroup 间的流水与同步、以及 epilogue/store 组织，而不是 WGMMA 运算量。V9 的 `wait`、`dispatch_stall`、`membar` 较高，与自写 producer/job 和屏障路径存在额外发射/同步开销这一解释相符；但聚合 stall 计数不能定位到具体源码行，不能把它写成已证实的单一根因。NCU 回放耗时含 profiler 开销，不是常规 benchmark latency；stall 指标的解释与限制见 [Nsight Compute 分析](../v11-pipeline-depth/性能分析与运行说明.md#L62)。

**结论：** 对这五个大 M shape，V9 和 CUTLASS 已经使用相同的主 tile、cluster、线程总量和 GMMA 指令数，主要差别落在 kernel 控制流与流水实现：CUTLASS 用 warp-specialized scheduler/mainloop/epilogue collective 组织 producer 与两个 consumer；V9 自己生成 job 并由单个 producer 线程驱动 TMA，再通过自写组间顺序、scale epilogue 和 TMA store 完成输出。对小 M，CUTLASS 还会切换 tile/cluster，而 V9 可能走不同 kernel 路径。性能差异因此是**kernel 实现路径与 shape 特化共同造成的**；现有 NCU 证据支持同步/发射路径是大 M 重点排查方向，但还不足以量化每一项的贡献。

## 4. 五个目标 shape：V9、V25、CUTLASS、cuDNN

这些 shape 是本轮选出的 V9 落后案例。测试使用同一台 H100、同一输入生成种子和同一 shape。V9/V25 对每个候选做 5 轮、每轮 20 个 CUDA event 样本；vLLM CUTLASS 和 cuDNN 各重复 5 次，每次 20 个 event 样本。表中时间取五轮结果中位数；TOPS 按 `2×M×N×K / (耗时μs×10^6)` 计算。脚本把 INT8 运算吞吐列标为 TFLOPS，这里用 TOPS 标明它是整数运算吞吐。

| M × N × K | V9 μs / TOPS | V25 μs / TOPS | vLLM CUTLASS μs / TOPS | cuDNN Graph μs / TOPS |
|---|---:|---:|---:|---:|
| 1024 × 5120 × 2048 | 38.486 / 558.0 | **31.973 / 671.7** | 25.619 / 838.3 | 26.745 / 802.9 |
| 8192 × 5120 × 2048 | 145.588 / 1180.0 | **125.359 / 1370.5** | 121.915 / 1409.2 | 133.363 / 1288.2 |
| 2048 × 2560 × 5120 | 81.629 / 657.7 | **59.816 / 897.5** | 49.930 / 1075.2 | 49.231 / 1090.5 |
| 8192 × 25600 × 5120 | 1696.019 / 1266.2 | **1560.874 / 1375.8** | 1650.476 / 1301.1 | 1429.910 / 1501.8 |
| 8192 × 24576 × 4096 | 1281.430 / 1287.1 | **1246.444 / 1323.2** | 1255.510 / 1313.6 | 1114.408 / 1479.9 |

五组 V25 都比 V9 快，延迟下降约 16.9%、13.9%、26.7%、8.0%、2.7%。V25 在 `M=1024` 和 `M=2048` 两组仍慢于 CUTLASS 和 cuDNN；在 `8192×5120×2048` 慢于 CUTLASS、快于 cuDNN；在两个 N 很大的 shape 上略快于 CUTLASS，但仍慢于 cuDNN。

五组 V9 的赢家配置相同；V25 选出的配置如下。这些差异说明 V25 的调优器找到了 V9 搜索/保留范围中没有胜出的 schedule 组合：

| Shape | V25 winner config |
|---|---|
| 1024 × 5120 × 2048 | `128×128×128 P6 cluster2 pingpong grid_three_quarters` |
| 8192 × 5120 × 2048 | `128×128×128 P6 cluster2 pingpong raster` |
| 2048 × 2560 × 5120 | `128×128×128 P6 cluster2 pingpong grid_three_quarters` |
| 8192 × 25600 × 5120 | `128×128×128 P5 cluster2 pingpong` |
| 8192 × 24576 × 4096 | `128×128×128 P5 cluster2 pingpong` |

## 5. Nsight 观察与后续方向

NCU 报告使用实际 V25 winner，没有把 profiler 下的耗时当作性能表数据。报告路径：

- M=1024：`/home/gehongyu/mygemm_h100_ab/results/v25-tilem64-autotune-20261201/profile-20261201/ncu_targets.ncu-rep`
- M=8192 大 N：`/home/gehongyu/mygemm_h100_ab/results/v25-tilem64-autotune-20261201/profile-20261201/ncu_large.ncu-rep`

| Shape / NCU 指标 | 观察 | 判断 |
|---|---|---|
| 1024 × 5120 × 2048 | grid 98 blocks，H100 有 132 SM；0.74 wave；achieved occupancy 13.44%；寄存器 168/thread；Compute throughput 40.31%，DRAM throughput 11.09% | 网格与占用率偏低，不能称为 HBM 带宽受限。TileM64 可能增加可调度 tile 数，但本轮 stage 4 没有胜过 TileM128；需要把 TileM64 winner 也单独跑 NCU，比较实际 grid、occupancy 与 stall。 |
| 8192 × 25600 × 5120 | grid 132，1 wave；achieved occupancy 13.87%；寄存器 168/thread；Compute throughput 91.29%，Tensor pipeline 约 92.2%；DRAM throughput 51.51%，Memory throughput 77.68%，约 1.73 TB/s | 当前更接近计算/Tensor pipe 受限，而不是单纯 HBM 带宽受限。下一步应检查 WGMMA 发射间隔、寄存器/shared-memory 占用和依赖等待；仅增加 TMA 搬运带宽不一定有明显收益。 |

大 M 的 NCU 显示 scheduler 每周期有可发射 warp 的比例约 21.81%，`No Eligible` 约 78.19%；报告还提示平均每 warp 有约 4.2 cycle 在等 L1TEX scoreboard dependency。它提示需要定位具体等待的 load/consumer 指令，但当前采集没有足够 source-counter 信息，不能据此直接指定某一行代码。

NSYS 报告路径：`/home/gehongyu/mygemm_h100_ab/results/v25-tilem64-autotune-20261201/profile-20261201/nsys-large.nsys-rep`，汇总在同目录 `nsys-large-stats.txt`。单次 profiling 捕获了 7 个目标 WGMMA kernel launch，总 GPU kernel 时间约 11.10 ms，中位单次约 1.584 ms，占该进程观测到的 GPU kernel 时间约 95.1%。这表明该样本的 GPU 工作主要花在目标 kernel；trace 中的 `cuLibraryLoadData` 约 99 ms 是库加载/初始化，不是 steady-state GEMM。`cudaLaunchKernel` API 的中位数约 27 μs，低于目标 kernel 的毫秒级运行时间；但 trace 混入初始化和 benchmark 准备，不能用这次单轮 trace 精确量化线上每次调用的 CPU 开销。

## 6. 数据位置与范围

V25 源码：`outputs/v25-persistent-tilem64/`。V9 源码快照：`outputs/v9-work/`。本次同机复测原始 CSV 位于服务器：

`/home/gehongyu/mygemm_h100_ab/results/v25-tilem64-autotune-20261201/rebench-same-run-20261201/`

其中有 `v9.csv`、`v25.csv`、`cutlass-r1.csv` 至 `cutlass-r5.csv`、`cudnn-r1.csv` 至 `cudnn-r5.csv`。stage 4 候选明细位于结果根目录下对应 `n<N>.k<K>/stages/stage_4.csv`。

本轮复测仅覆盖上表五个 shape，没有重跑全部 288 个 shape；NCU/NSYS 数值用于定位，不代替正式 benchmark。抽样正确性检查不等同于对所有输出元素逐项做全精度验证。CUTLASS 与 cuDNN 的内部 kernel 配置没有从库中取出，因此文中不对其确切 tile、warp specialization 或指令流水做未经证实的断言。

## 7. V9–V25 版本演进与每版改动

### 7.1 先看版本关系

下图里的箭头表示代码快照的演进顺序，不代表每个实验的改动都累积到了后续版本。V12–V23 是围绕持久化 WGMMA kernel 做的一组局部实验；其中多次撤销上一版的改动。V24 重新从 V11 的调优与 kernel 基础出发，只选入 V22 的 consumer stage 索引改动；V25 再在 V24 上增加 persistent `TileM=64`。

```mermaid
flowchart LR
    V9 --> V10 --> V11 --> V12 --> V13 --> V14 --> V15 --> V16 --> V17 --> V18 --> V19 --> V20 --> V21 --> V22 --> V23
    V11 -. 调优与 persistent 基础 .-> V24
    V22 -. clustered consumer stage 索引 .-> V24
    V24 --> V25
```

### 7.2 逐版改动

| 版本 | 这一版改了什么 | 代码位置 | 在后续版本中的去向 / 验证情况 |
|---|---|---|---|
| **V9** | 作为这轮版本序列的基线，同时 autotune 两个独立 kernel family：Warp MMA 和 WGMMA。分 stage 扩展候选，WGMMA 的 Stage 4 加入固定 `128×128×128`、P6、cluster pingpong 候选。两个 family 是不同模板，由调优结果选路。 | [候选生成](../v9-work/experiments/h100_w8a8/latest_tuning.py)、[WGMMA host/kernel](../v9-work/experiments/h100_w8a8/native_sm90_int8.cu)、[pingpong device kernel](../v9-work/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | 后续调度和流水实验都以它的双 family 调优为背景；它不搜索 V10 的多种 persistent 调度，也不搜索 V11 的 persistent pipeline 深度。V9 性能基线见本文第 4 节。 |
| **V10** | 为 persistent pingpong 增加四种 job 调度：默认顺序、raster、half-grid、three-quarter-grid。它们改变 CTA 获取输出 tile 的顺序或网格大小，不改变 GEMM 数学与 WGMMA tile。 | [Stage 4 候选](../v10-work/experiments/h100_w8a8/latest_tuning.py)、[调度与网格启动](../v10-work/experiments/h100_w8a8/native_sm90_int8.cu)、[job 映射](../v10-work/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | V11 保留这些调度并继续搜索 pipeline 深度。5 个 shape 的候选测试中，新调度对部分 shape 有约 1%–3% 改善，也有退化；V10 完整 288-shape autotune 未运行，另有一个单 shape 短调优冒烟验证。 |
| **V11** | 将 persistent kernel 的 shared-memory tile、barrier、TMA pipeline 从固定 6 stages 改成模板参数 `Stages`，Stage 4 搜索 P3–P6 × 4 种 V10 调度，共 16 个组合（过滤前）。更少 stage 可能省 shared memory、增加驻留；更多 stage 可能隐藏更长的搬运延迟。 | [Stage 4 搜索](../v11-pipeline-depth/experiments/h100_w8a8/latest_tuning.py)、[Stages 参数化的 pingpong kernel](../v11-pipeline-depth/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | V24 以 V11 的多 stage / 多调度候选为基础。H100 测了 5 个 shape、每 shape 16 个候选；大多数最佳项仍是 P6，P3/P4 没有稳定普遍收益。未覆盖全部 288 个 shape。结果见 [V11 分析](../v11-pipeline-depth/性能分析与运行说明.md)。 |
| **V12** | 尝试把每个 consumer warpgroup 处理的 A 行 scale 从全局内存读入 shared memory，供 epilogue 复用，减少同一 M tile 反复读取 `SFA`。代价是增加 shared-memory 占用。 | [shared scale 缓存与 epilogue](../v12-ascale-cache/experiments/h100_w8a8/native_sm90_pingpong_device.cuh)、[启用宏](../v12-ascale-cache/experiments/h100_w8a8/CMakeLists.txt) | 这是独立的 scale 微实验。相对 V11，它把 Stage 4 收窄回固定 P6 / 默认 persistent 调度；因此 V12 不能视作“保留 V11 全部搜索再叠加缓存”。当前本地快照没有附带这版的性能 CSV。 |
| **V13** | 改试线程局部寄存器缓存：每个 consumer 线程先读出其 epilogue 对应的 A scale，再重复用于输出转换，避免 V12 的 shared-memory 缓存访问。它用寄存器换共享内存/重复 global load，可能增加寄存器压力。 | [寄存器缓存](../v13-ascale-regreuse/experiments/h100_w8a8/native_sm90_pingpong_device.cuh)、[编译宏](../v13-ascale-regreuse/experiments/h100_w8a8/CMakeLists.txt) | 这是对 V12 shared-cache 方案的替代，不是叠加：代码移除了 `a_scale` shared 数组。当前本地快照没有附带这版的性能 CSV。 |
| **V14** | 在 WGMMA accumulator 的异步计算与普通寄存器读取/epilogue 交界处增加 `cute::warpgroup_fence_operand(accum)`，让 accumulator 的 warpgroup 依赖边界显式化。 | [两处 accumulator fence](../v14-wgmma-fence/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | 这版同时撤掉 V13 的 A-scale 寄存器缓存，因此不是只改 fence 的严格单变量对照。当前本地快照没有附带这版的性能 CSV。 |
| **V15** | 对 `pingpong_scale` 路径取消 `MYGEMM_NATIVE_PINGPONG_STORE2`，让 epilogue 只分配一个 shared 输出缓冲区；原来两个缓冲区可让第一半 TMA store 与第二半转换重叠，单缓冲减少 shared-memory，但需要等待写回后复用。与此同时 V15 删除了 V14 加入的两处 accumulator fence。 | [单/双输出缓冲定义与写回](../v15-single-output/experiments/h100_w8a8/native_sm90_pingpong_device.cuh)、[scale 路径取消 STORE2](../v15-single-output/experiments/h100_w8a8/CMakeLists.txt) | V15 相对 V14 同时改变输出缓冲数和 fence，不能把性能差异单独归因于其中一项。单缓冲只影响 scale 路径，并非整个项目所有 kernel 都改为单缓冲。 |
| **V16** | 将 clustered CUTLASS pipeline 的 consumer 等待改成 `consumer_try_wait(state)` 取得 token，再用 `consumer_wait(state, token)` 等待该 token。它测试 CUTLASS pipeline 的两阶段等待接口；代码紧接着就 wait，因此不能仅凭 API 名称认定它已与其他工作重叠。 | [consumer token wait](../v16-consumer-trywait/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | V17 撤掉 try-wait，恢复普通 `consumer_wait(state)`，所以 V16 的等待写法没有进入 V24/V25。当前本地快照没有附带这版的性能 CSV。 |
| **V17** | clustered CUTLASS pipeline 的 shared-memory stage 号改从 `consumer_read_state.index()` 取；手动 barrier 和非 clustered 路径仍按 `sequence % kStages` 算。目的是让计算侧 stage 与 CUTLASS pipeline 状态一致。 | [stage 索引与等待](../v17-pipeline-index/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | 同时恢复普通 `consumer_wait`，撤掉 V16 try-wait。V22 又在此索引上加 warp 内广播；V24/V25 使用的是广播后的形式。 |
| **V18** | 对 job 坐标计算加 32-bit 快速分支：`job <= 0xffffffff` 时先转为 `uint32_t` 再做商/余数；更大 job 保留 64-bit 路径。目标是减少常见 job 范围内 64-bit 除法/取模开销，不改 job 到 tile 的映射结果。 | [job 坐标快路径](../v18-job-index/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | V19 删除这条快路径，回到 64-bit 计算；因此它没有进入 V24/V25。当前本地快照没有附带这版的性能 CSV。 |
| **V19** | 对 clustered CUTLASS pipeline 路径的 stage 访问加 `switch(stage)`，把 0–5 分别写成 `cute::Int<S>` 编译期索引，使 CuTe 可按静态 stage 生成访存/fragment 代码；其余路径继续用运行时 stage。该实验针对固定 6 stages。 | [静态 stage 分支](../v19-static-stage/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | 同时撤掉 V18 的 32-bit job 快路径。V20 删除静态 switch，V24/V25 也未保留此实现。 |
| **V20** | A/B shared-memory 分片和 fragment 构造统一改用 `tiled_mma.get_slice(0)`，不再按当前 consumer 线程选择 slice；尝试让各 consumer 线程以同一 slice 生成 A/B fragment。 | [统一 slice 的 fragment 构造](../v20-uniform-descriptor/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | 同时撤掉 V19 的静态 stage switch。V21 恢复 per-thread slice；V24/V25 不采用 V20 的 slice 0 方案。 |
| **V21** | 恢复按 consumer 线程取得 `thread_mma` slice。MMA 循环改成：首个 K tile 显式遍历内部 K 子片段并将首个累加设为 Zero；后续 K tile 通过一次 `cute::gemm` 传入完整 K 子维度，目标是改变 CUTLASS/CuTe 主循环的发射粒度。 | [thread slice 和 K 主循环](../v21-cutlass-mma-loop/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | 这是一次主循环组织实验，不改变 INT8×INT8→INT32 的结果定义。V22 恢复逐 K 子片段循环；V24/V25 未保留这项改法。当前本地快照没有附带这版的性能 CSV。 |
| **V22** | clustered CUTLASS pipeline 读取 `consumer_read_state.index()` 后，用 `__shfl_sync(..., lane 0)` 在 warp 内广播 stage 号；非 clustered/manual-barrier 仍使用序号取模。这样同一 warp 的 stage 选择明确一致。同时恢复 V21 之前逐 K 子片段的统一 MMA 循环。 | [warp stage 广播和 MMA 循环](../v22-uniform-stage/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | V24 选入了这项 stage 索引实现，并将它推广到可调 `Stages`。V21 的 K 循环改法没有保留。 |
| **V23** | 只调整 FP32 epilogue 的 scale 乘法顺序：从 `(accum × SFA) × SFB` 改成 `(accum × SFB) × SFA`，对齐 CUTLASS 的运算顺序。数学实数结果相同，但 FP32 舍入路径可能略有不同；乘法数量并没有减少。 | [scale 运算顺序](../v23-cutlass-scale-order/experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | 这是独立的数值/生成代码实验。V24 从 V11 和 V22 选取代码，epilogue 仍是 `(accum × SFA) × SFB`，所以 V23 的 scale 顺序**没有进入 V24/V25**。当前本地快照没有附带这版的性能 CSV。 |
| **V24** | 把 V11 的分 stage 搜索、P3–P6 和四种 persistent 调度作为候选基础；把 V22 的 clustered consumer stage 索引改为读取 pipeline 状态并在 warp 内广播。Stage 4 搜索 P3–P6 × schedule 1–4，再经过 shape/资源过滤和 TopK。 | [V24 Stage 4 候选](experiments/h100_w8a8/latest_tuning.py)、[stage 状态广播](experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | 这是有选择的合并，不是 V12–V23 全部功能的总和：没有 V13 scale 寄存器缓存、V14 fence、V15 单缓冲、V16 try-wait、V18 job 快路径、V19 静态 stage、V20 slice 0、V21 K 循环或 V23 scale 顺序。本文 V25 对比结果以 V24 为代码父版。当前本地快照没有 V24 独立全量性能表。 |
| **V25** | 在 V24 persistent WGMMA Stage 4 中增加 `TileM=64`，保留 `TileM=128`；TileM 传入 shared-memory A 布局、persistent job 映射、A/C TMA 描述、输出 fragment 和资源检查。它改变每个 CTA 覆盖的 M 行数，不改变 WGMMA 运算。 | [TileM 搜索](experiments/h100_w8a8/latest_tuning.py)、[persistent kernel / TMA / 资源检查](experiments/h100_w8a8/native_sm90_int8.cu)、[device tile 与输出](experiments/h100_w8a8/native_sm90_pingpong_device.cuh) | 五个目标 shape 的 Stage 4 中 TileM64 均未胜过 TileM128；最终赢家也全是 TileM128。V25 相比 V9 的提升不能归因于 TileM64，主要反映 V24 调度/流水候选空间和本次搜索结果。数据见本文第 2、4 节。 |

### 7.3 如何理解这串版本号

1. **V10–V11 改的是调度搜索空间。** V10 改 persistent CTA/job 的映射和网格规模；V11 让 persistent pingpong 的 stage 深度成为可搜索参数。它们保留原 kernel 家族，不是新换一套 GEMM 数学实现。
2. **V12–V15 是 scale、accumulator 边界和 epilogue 缓冲的小实验。** A scale 放 shared、放寄存器、加/去 fence、单/双输出缓冲分别有不同资源和同步代价；快照之间并非都叠加，且 V15 一次改了两项，比较时不能当成干净的单变量消融。
3. **V16–V23 是 pipeline 状态、job 索引、CuTe 编译期索引、MMA 循环和 scale 顺序实验。** 这些主要改变代码生成或同步/索引表达。当前归档中没有每版配套的 H100 性能 CSV，因此只能确认改动目标，不能据此排序哪版更快。
4. **V24 才是选择性整合版本，V25 在此基础上试 TileM64。** 不能把 V9 到 V25 理解成“每一版优化都自动留在最新版”。判断实际执行路径，应看 V24/V25 的候选生成、资源过滤、TopK 与最终 `best_config.csv`，而不是只看版本号。

### 7.4 性能验证范围

- **有单独性能证据：** V10 的代表性候选测试和单 shape 短调优；V11 的 5-shape、16-candidate Stage 4 测试；V25 的五个目标 shape 和 profiler 记录。各自范围已在本节及本文前文标出。
- **只有代码快照证据：** V12–V23 的本地版本目录未包含各自完整的 H100 性能 CSV/日志。文中描述的是源码可见的优化尝试，不表示已获得性能提升。
- **不能跨版本直接归因：** V25 对 V9 的同机性能差异同时包含调度/流水候选空间、候选筛选与最终配置变化；TileM64 本身在五组目标 shape 都没有胜出。要判断 V10–V23 每个微改动的收益，需要在同一 H100、同一输入和同一计时流程下做逐版配对复测。
