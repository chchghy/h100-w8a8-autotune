# H100 W8A8 Per-Channel GEMM（mygemm）优化演进与 vLLM CUTLASS 对照报告

> **更新日期**：2026-12-15  
> **当前最新与推荐统一库**：**V18**（`/home/gehongyu/mygemm_h100_ab/mygemm/v18`，`latest -> v18`，25/25 单元测试通过；全量 288-shape 同轮配对 **276 / 288 = 95.8%** 胜出 vLLM CUTLASS，**286 / 288 = 99.3% ≥ 0.98×**，最低 `0.9752×`，几何平均 **`1.0579×`**，全部 9 个 M 档位几何平均 `> 1.00×`，其中 `M=1..16`、`M=64`、`M=3072` 均 100% 胜出，配套表格见 [V18_vs_CUTLASS.xlsx](../results/性能对照/V18_vs_CUTLASS.xlsx)）。  
> **上一完整里程碑**：**V17**（`/home/gehongyu/mygemm_h100_ab/mygemm/v17`，**264 / 288 = 91.7%** 胜出，几何平均 **1.0501×**，表格见 [V17_vs_CUTLASS.xlsx](../results/性能对照/V17_vs_CUTLASS.xlsx)）。  
> **文档说明**：本文按 `mygemm/v1`–`mygemm/v18` 主线版本体系，系统梳理各阶段算法与内核演进、`torch.profiler` / `ncu` 硬件剖析证据及全量 288-shape 同轮实测结论。

---

## 1. 项目概览与核心成果

### 1.1 数学定义与数据布局

本项目面向 NVIDIA H100 80GB（SM 9.0a）优化已量化输入的 per-channel W8A8 GEMM：

$$C[m, n] = \mathrm{BF16}\!\left(\left(\mathrm{float}\!\left(\sum_{k=0}^{K-1} A[m, k] \cdot B[n, k]\right) \cdot \mathrm{SFA}[m]\right) \cdot \mathrm{SFB}[n]\right)$$

| 张量 | 数据类型与物理布局 | 说明 |
|---|---|---|
| `A` | `INT8 [M, K]`（行主序） | 激活输入，计时外已完成量化 |
| `B` | `INT8 [N, K]`（行主序） | 权重物理张量，传入算子等效逻辑 `[K, N]` 列主序 |
| `SFA` | `FP32 [M]` | 每行（activation channel）一个 scale |
| `SFB` | `FP32 [N]` | 每输出通道（weight channel）一个 scale |
| `C` | `BF16 [M, N]`（行主序） | 无 bias、无 zero-point、无 grouped GEMM |

### 1.2 测试环境与统一评测口径

- **硬件与工具链**（`jiuding-h100`）：NVIDIA H100 80GB HBM3（132 SM，50 MB L2，227 KiB/SM opt-in SMEM），Driver 535.161.08，`nvcc` 13.3.33，CMake 3.28.3，CUTLASS 4.4.2，`/flagos/bin/python3`（Python 3.12.13 + PyTorch 2.11.0+cu130）。
- **基准对照**：同进程加载 vLLM `_C_stable_libtorch.abi3.so` 中的 `torch.ops._C.cutlass_scaled_mm`。
- **全量集合**：12 组 `(N, K)` × 24 个 `M`（`1..16, 32, 64, 128, 1024, 2048, 3072, 4096, 8192`）= **288 个 shape**。
- **计时与校验口径**：
  - 每次迭代前清零 256 MiB cache buffer（在 CUDA start event 之前）；每轮采集 20 次 CUDA event 耗时，排序后去掉最慢 5%（保留 19 次）取均值；搜索阶段取 3 轮中位数，final 与同轮 CUTLASS 对照取 **10 轮中位数**。
  - 加速比统一定义为 `baseline_us / current_us`（`> 1.0` 表示当前版本更快）；吞吐按 `2*M*N*K / (us * 1e6)` 计算（严格单位 INT8 TOPS，历史表中 TFLOPS 为同一 2MNK 口径）。
  - 自动化正确性校验采用抽样比对（最多 8 行 × 64 列，FP64 精确整数点积后按 `(float(dot)*SFA)*SFB` 转 BF16，`rtol=0.01, atol=0.001`），不等同于全矩阵逐元素校验。

### 1.3 里程碑全量 288-shape 对比总览（vs vLLM CUTLASS）

| 版本 | 对比口径 | 胜率 (vs CUTLASS) | 全量几何平均 | 最低–最高 | 关键说明 |
|---|---|---:|---:|---:|---|
| **V12** | 跨批次历史参考 | 127 / 288 (44.1%) | 0.9820× | 0.862–1.093× | 引入 Grid-Stride 尾波与 FullM |
| **V14** | 同轮交错（288 项） | 257 / 288 (89.2%) | 1.0483× | 0.931–1.147× | 小 M 转置（V13）+ ClusterM 扩展 |
| **V17** | 同轮交错（288 项） | 264 / 288 (91.7%) | 1.0501× | 0.948–1.166× | Stages=6..9 深流水 + warp-uniform + Cluster4/8 分流；全部 9 个 M 档位几何平均 > 1.00× |
| **V18（最新/推荐库）** | 同轮交错（288 项） | **276 / 288 (95.8%)** | **1.0579×** | **0.975–1.200×** | 守卫式 2D Swizzle + `64×64×256` 预取/半 epilogue + 守卫式 `Raster` 满波相邻调度（`m_tiles < 32 \|\| n_tiles >= 64`）+ 决赛多样性与热稳态预热；**创全量胜率与几何平均新高**，`286/288 (99.3%) ≥ 0.98×`（3 项 `M=8192` 积热项经独立降温同轮复测） |

---

## 2. 版本体系总览（V1–V18）

服务器 `/home/gehongyu/mygemm_h100_ab/mygemm/` 下直接并列存放主线 **`v1`–`v18`**（`original -> v1`，`latest -> v18`）：

| 版本 | 目录 | 核心机制与定位 | 关键里程碑 / 实测范围 |
|---|---|---|---|
| **V1** | `mygemm/v1` | 原版 Warp MMA（`m8n8k16`）与双缓冲基线 | 基线实现 |
| **V2** | `mygemm/v2` | 安全范围（`K ≤ 131071`）INT32 全 K 累加与单 slice 直接 epilogue | 消除热循环 FP32 转换 |
| **V3** | `mygemm/v3` | 16B `cp.async`、`m16n8k32`、`ldmatrix.x4/x2`、`launch_bounds` | Warp MMA 成熟形态 |
| **V4** | `mygemm/v4` | 转向 SM90 128 线程 warpgroup WGMMA（保留 `cp.async`） | 计算核心切换至 Hopper WGMMA |
| **V5** | `mygemm/v5` | 引入 TMA tensor map 整块搬运与事务 barrier | 搬运机制切换至 TMA |
| **V6** | `mygemm/v6` | TMA 多级流水、独立 producer、TMA store 与 `MGroup` 排布 | 流水与输出写回完善 |
| **V7** | `mygemm/v7` | 384 线程 Persistent Pingpong + Cluster2 + `PipelineTmaAsync` | 跨 tile 重叠执行 |
| **V8** | `mygemm/v8` | Scale 广播、单 tile 与 Pingpong 统一模板入口及参数生成式调优 | 统一入口建立 |
| **V9** | `mygemm/v9` | Warp MMA 与 WGMMA 联合分阶段调优（按 N/K 全 stage，逐 M 筛选） | 首次全量 288-shape 联合调优 |
| **V10** | `mygemm/v10` | Persistent tile、`P3–P6` 流水、CTA `GridFraction` 与 stage 索引广播 | 调度空间全面开放 |
| **V11** | `mygemm/v11` | `AScalePolicy`（0/1/2）、单/双输出缓冲与 32-bit job 坐标快路径 | Epilogue 策略可搜索 |
| **V12** | `mygemm/v12` | Consumer 独立 Grid-Stride 尾波调度、`FullM` 快路径、首 K 块剥离、scale 寄存器复用 | 目标 shape 距 CUTLASS 仅 ~1%；全量 127/288 |
| **V13** | `mygemm/v13` | 小 M 转置 WGMMA（`Cᵀ = B × Aᵀ`，`64×8`/`64×16`）与 DP4A 探索 | 192 个小 M（`M≤16`）100% 胜出 CUTLASS |
| **V14** | `mygemm/v14` | 多级 Cluster（4/8/16）、B Multicast 与转置候选覆盖扩至 `M≤128` | 全量同轮 **257/288 (89.2%)**，geomean 1.0483× |
| **V15** | `mygemm/v15` | 宽输出 tile `64×256×128` Persistent Pingpong（贯穿 SMEM/TMA/WGMMA/epilogue） | 增强宽 N 场景下 A 复用 |
| **V16** | `mygemm/v16` | 分路线 Stage 调优引擎（6 family 独立父池、TopK 收缩、中位数 `retain()`、受限 Split-K2） | 搜索稳定性与收敛效率大幅提升 |
| **V17** | `mygemm/v17` | 深流水（`Stages=6..9`）、`warp-uniform` 流水线、STMatrix/TryWait/ScaleRegs 预取与 Cluster4/8 分流 | 全量同轮 **264/288 (91.7%)**，geomean **1.0501×** |
| **V18** | `mygemm/v18` | `M≥8192 && N≥12800` 守卫式 2D Swizzle、非 persistent `64×64×256` 预取/半 epilogue、`Raster` 守卫式满波相邻调度（`m_tiles<32\|\|n_tiles>=64`）、Pingpong 主循环清理与决赛多样性/热稳态预热 | **全量同轮 276/288 (95.8%)，geomean 1.0579×（最新推荐库）** |

---

## 3. 架构与算法演进详解

### 3.1 V1–V12：从 Warp MMA 到 Persistent Pingpong 成熟基线

1. **Warp MMA 演进（V1–V3）**：从原版 `m8n8k16` + 每 K tile 转 FP32（V1），演进到安全范围（`K ≤ 131071`）内 INT32 全 K 累加与单 slice 直接输出（V2），再到 16B `cp.async`、`m16n8k32`、`ldmatrix.x4/x2` 与 `launch_bounds`（V3）。
2. **SM90 原生算子跃迁（V4–V7）**：切换到 128 线程 warpgroup `SM90_64x*x32_S32S8S8_SS_TN` WGMMA（V4）→ TMA tensor map 整块搬运（V5）→ 多级流水、独立 producer、TMA store 与 `MGroup`（V6）→ 384 线程（1 producer + 2 consumer warpgroup）Persistent Pingpong + Cluster2 + `PipelineTmaAsync`（V7）。
3. **联合分阶段搜索与 V12 突破（V8–V12）**：统一 Warp MMA 与 WGMMA 联合搜索（V9），将 persistent 网格/`P3–P6`（V10）及 `AScalePolicy`/`OutputStages`（V11）纳入搜索；V12 进一步加入**独立 consumer Grid-Stride 尾波调度**（最大单项收益，+9.5%–13.9%）、**`FullM` 满 tile 快路径**（+1.1%–6.0%）、**首 K 块剥离**与 **scale 寄存器复用**，将两个目标 shape 追至距 CUTLASS 仅 ~1%。

![v1–v8 独立进程性能曲线](assets/version-comparison-isolated-20261126-000559/versions_separate.png)

![v1–v8 相邻版本加速比](assets/version-comparison-isolated-20261126-000559/adjacent_speedup.png)

![V9–V12 两个目标 shape 的 autotune winner 加速比热力图](assets/v9-v12-two-shape/autotune_speedup_heatmap.png)

### 3.2 V13：小 M 转置 WGMMA（`Cᵀ = B × Aᵀ`）

- **问题根源（为什么普通 WGMMA 在小 M 上很慢）**：
  Hopper 架构的硬件 `wgmma.mma_async` 指令要求矩阵块的行维度 **`TileM` 固定为 64 的整数倍**（即至少 64 行），而列维度 `TileN` 支持精细步长（最小可到 **8 或 16**）。当大模型进入 Decode 推理阶段时，Batch Size 很小（`M = 1..16`）：若直接按正常方向算 `C = A × Bᵀ`，哪怕 `M = 1`，硬件也必须按 `TileM = 64` 发射指令，其中 **63 行全为无效填充（有效计算利用率仅 `1/64 = 1.56%`）**，且大量搬运和累加寄存器被白白浪费。
- **核心原理（Host 侧交换 TMA 描述符，零拷贝算转置）**：
  利用线性代数恒等式 $C^T = (A \cdot B^T)^T = B \cdot A^T$：
  1. **逻辑角色互换，无需物理转置**：原问题中 `A` 是 `[M, K]`（行很少）、`B` 是 `[N, K]`（行数 `N` 很大，通常 `2560..25600`）。我们**不在显存里真正转置任何矩阵**，而是在 Host 侧构造 TMA Tensor Map 描述符时，把 `B` 绑定到 WGMMA 的左操作数通道（对应硬件 64 行维度，因为 `N` 很大，64 行 100% 满载！），把 `A` 绑定到右操作数通道（对应硬件可缩小的 `TileN = 8` 或 `16` 维度）。
  2. **窄 Tile 高效计算**：用 `64 × 8 × 256` 或 `64 × 16 × 256` 的窄 tile 完成 WGMMA 累加，计算浪费率从 `98.4%` 骤降至极低水平，同时 128 线程 warpgroup 的全部算力都能打在有效的 `N` 维度上。
  3. **Epilogue 坐标映射写回**：累加完成后结果在寄存器中是逻辑上的 `Cᵀ[n, m]`，只需在 Epilogue 写出阶段交换行列索引，乘以对应的 `SFB[n]` 和 `SFA[m]` 后直接按行主序写回原 `C[m, n]`，端到端零额外显存读写。
- **实测效果**：该路线在 192 个小 M shape（`M = 1..16`）上彻底奠定胜局（V17/V18 实测均实现 **192/192 = 100% 胜出 CUTLASS**，几何平均 **`1.0664×`**）。同期探索的 DP4A 路径保留在独立实验源码中。

### 3.3 V14：Persistent Pingpong、多级 Cluster（4/8/16）与 B Multicast

- **核心概念拆解**：
  1. **什么是 Persistent Kernel（常驻核函数）**：
     传统 GEMM 为每个输出 tile 启动一个 CTA（例如 `4096×4096` 按 `128×128` 切分需要启动 1024 个 CTA），由硬件调度器分多轮派发；每次 CTA 销毁重建都会丢失 SMEM 状态，且最后一轮常出现“尾波（Wave Quantization）”，部分 SM 空转。**Persistent Kernel** 固定只启动不超过 GPU SM 总数（H100 为 132 个，通常取 `128` 或 `132`）的 CTA，让每个 CTA 常驻在 SM 上，内部通过 `for` 循环不断领取下一个输出 tile，彻底消除重复启动开销并大幅缓解尾波不均。
  2. **什么是 Pingpong（乒乓双消费者流水）**：
     一个 CTA 内配置 **384 个线程 = 3 个 Warpgroup**（1 个 Producer 专职发 TMA 异步搬运，2 个 Consumer 专职做 WGMMA 矩阵乘和 Epilogue 写回）。通过硬件 `MathOrderBarrier`（数学序屏障），两个 Consumer 像打乒乓球一样**错峰交替**：当 Consumer 0 占用 Tensor Core 执行 WGMMA 主循环时，Consumer 1 同步执行上一个 tile 的 Epilogue（INT32→FP32、乘 scale、转 BF16、TMA Store 写回）；Consumer 0 算完交棒给 Consumer 1 做 WGMMA，自己转入 Epilogue。由此把 Epilogue 延迟几乎完全隐藏在 Tensor Core 计算背后，让 Tensor Core 持续满转。
  3. **什么是 Thread Block Cluster 与 TMA B Multicast（`ClusterM = 4/8/16`）**：
     Hopper 架构引入了高于 CTA 的硬件层级 **Cluster**（将多个位于同一 GPC 内的 CTA 绑定在一起，共享分布式共享内存 DSMEM）。在 GEMM 中，沿 M 方向相邻的 `ClusterM` 个 CTA 计算不同的 A 行块，但它们**需要完全相同的 B 权重块**。启用 TMA Multicast 后，硬件只需从 HBM/L2 读取 **1 次** B tile，即可通过片上网络同时广播（Multicast）到 Cluster 内所有 `ClusterM` 个 CTA 的 SMEM 中，将权重 B 的全局显存/L2 带宽流量直接降低至原来的 `1 / ClusterM`。
- **V14 核心改动**：将 Persistent Pingpong 的 `ClusterM` 从 2 扩展到 **4、8 与 16**（Cluster16 通过 `cudaFuncAttributeNonPortableClusterSizeAllowed` 解锁），显著降低大 M / 宽 N 下的权重访存压力；同时将小 M 转置 `TileN=16` 覆盖扩展至 `M≤128`，使 `M=32/64/128` 也可在原方向与转置视角间竞争。
- **实测结论与负向消融教训**：
  - 全量 288-shape 同轮对比首次达到 **257/288（89.2%）胜出 CUTLASS，几何平均 1.0483×**；剩余 31 项落后集中在 `M=32/64/128/2048/8192`。
  - 同期对两项假设进行了专项消融验证并淘汰强制使用：**`M=128` 固定 `64×128×128` 非 persistent Cluster2 路径**（5 项全败，几何平均 `0.7589×`）与**单 consumer warpgroup 256 线程构建**（31 项几何平均 `0.9540×`，弱于双 consumer 的 `0.9859×`，大 M 15/15 项双 consumer 胜出 +5.5%）。因此主线默认保持 **2 consumer**，仅保留 `--consumer-groups 1` 作为可选构建开关。

### 3.4 V15：宽输出 Tile（`TileN = 256`）Persistent Pingpong

- **动机与设计**：标准 `128×128` tile 每次加载 A 块后仅与 128 列 B 相乘。在宽 N 场景（如 `N = 12800 / 24576 / 25600`）下，增大 `TileN` 到 256 可使每份加载进 SMEM 的 A 数据参与 **2 倍列数**的计算，进一步提升算术强度、降低 A 的访存占比；同时把 `TileM` 缩为 64 以控制累加器寄存器与 SMEM 不超限。
- **核心改动**：新增 `TileM=64, TileN=256, TileK=128, Stages=4/5` 的 persistent 种子（限定 `M≥1024, N≥5120`），将 `TileN` 模板参数贯穿 `SmemLayoutB`、TMA descriptor、WGMMA 累加器片段、scale 缓存与按 64 列分段的 epilogue。

### 3.5 V16：6 路线分池 Stage 调优引擎、中位数 Retain 与 TopK 参数演进

- **为什么需要重构调优引擎**：
  在 V14–V15 中，所有路线共用一个全局保留池（`RETAIN = 60`）和 6 阶段统一 TopK，容易出现两个问题：（1）候选数量庞大的 `warp_mma` 或某条路线在早期阶段挤占其他路线的名额；（2）保留策略按 `min(old, new)` 取历史最低值，一旦某个平庸配置在某次偶发高频波动下跑出一个异常低延迟，就会永久占据前排、污染决赛。
- **6 条路线（Family）定位与分池维护（每 Family 独立上限 `RETAIN = 30`）**：
  V16 将全部算子实现拆分为 **6 个互不挤占的独立 Family 候选池**，每池单独维护最多 30 个历史最优候选，并按 `STAGE_SCHEDULE` 逐阶段只扩展单个 Family 的单一维度参数（且同一 `(N, K)` 下跨 M 合并编译去重）：
  1. `warp_mma`：传统 Warp 级 `m16n8k32` + `cp.async` 路线，支持 `K_slice` / `K_split` 规约，主要在极小 M 或特殊长 K 场景兜底；
  2. `wgmma`：非 Persistent 单 tile WGMMA（如 `64×64×256`、`128×128×128`），无常驻循环与 Cluster 同步开销，在中小 M（`M = 32/64/128`）优势明显；
  3. `persistent_wgmma`：384 线程 Persistent Pingpong + Cluster（2/4/8/16）主力路线，称霸中大 M（`M ≥ 128`）；
  4. `smallm_transpose`：V13 引入的 `Cᵀ = B × Aᵀ` 窄 tile 转置 WGMMA，垄断 `M = 1..16`（192 项全胜）；
  5. `wgmma_fixed`：面向固定常见尺寸的轻量直连特化路径；
  6. `wgmma_splitk`：受限 WGMMA Split-K2 路径（mode `40000000`），针对 `M` 较小且 `K` 极长（如 `K=12800`）并行度不足的场景拆分 K 维。
- **中位数更新（Median Retain）**：将 `retain()` 中的分数更新由 `min(old, new)` 替换为**本轮多轮实测中位数**，彻底杜绝偶发单次噪声永久锁死排名。
- **Stage 调度与 TopK 参数修改前后完整对照表（V14–V15 → V16–V17 → V18）**：

| 维度 / 阶段 | V14–V15（修改前：全局混池） | V16–V17（分池 + 收缩 TopK） | V18（放宽 Persistent + 决赛保送） | 修改原因与效果 |
|---|---|---|---|---|
| **候选保留池 `RETAIN`** | 全局混池 `60` | **每 Family 独立 `30`** | 每 Family 独立 `30` | 防止单一高数量路线挤占其他路线 |
| **保留打分策略** | `min(old, new)` 历史最低 | **本轮多轮中位数** | 本轮多轮中位数 | 消除单次偶发波动导致的误选 |
| **Stage 调度结构** | 全局 6 阶段混跑 `STAGE_TOPK = (60, 30, 30, 10, 10, 10)` | **16 步分 Family 单维度精细扩展** | 16 步分 Family 单维度精细扩展 | 每次只变一个维度，大幅削减编译与搜索组合爆炸 |
| `warp_mma` (`base / k_slice / k_split / grid / swizzle`) | 混入全局 `60/30/30/10/10` | `30 / 20 / 20 / 8 / 8` | `30 / 20 / 20 / 8 / 8` | 保留小 M 搜索宽度，后期快速收敛 |
| `wgmma` (`base / tile_k / pipeline / tma_store / m_group`) | 混入全局 `60/30/30/10/10` | `8 / 8 / 8 / 8 / 6` | `8 / 8 / 8 / 8 / 6` | 非 persistent 空间小，TopK=6..8 即可全覆盖 |
| `smallm_transpose` (`exhaustive`) | 混入全局 | `20`（全枚举） | `20`（全枚举） | 192 项 `M≤16` 100% 胜出保障 |
| `wgmma_fixed` / `wgmma_splitk` | — / 无 | `1` / `1` | `1` / `1` | 固定/受限特化点直接入池竞争 |
| `persistent_wgmma.seed` | 混入全局 | `6` | `6` | 保留 `64×128`/`128×128`/`64×256` 等核心种子 |
| **`persistent_wgmma.cluster_m`** | 混入全局 `10` | `4` | **`6`（+50%）** | 放宽 Cluster 维度保留数，避免 `Cluster2/4/8` 过早被剪 |
| **`persistent_wgmma.scale_output`** | 混入全局 `10` | `4` | **`6`（+50%）+ 去重 `a_scale_policy`** | `SCALE_REGS=ON` 下 `a_scale_policy=0/1/2` 等价，去重后把 6 个名额全部留给有效 `OutputStages` 与 `Stages` 组合 |
| **决赛选拔（`final`）** | 合并池无差别截断 | 合并池按分数截断 | **`select_final_candidates()`**：过滤慢 `>2×` 的 `warp_mma` + 按 `(cluster_m, is_raster)` 保送（最多 8 项，保住 `cluster2` P5/P6）+ 大 M 热稳态预热 | 防止 3.5 ms `warp_mma` 冷却 GPU 干扰大 M 决赛，确保高/低功耗配置在同等热稳态下公平决胜 |

- **关于 `(2048, 5120, 4096)` 历史 5.76% 波动的归因结案**：
  - Stage 日志追踪证实旧 winner `mode 9070` 完整进入并实测于 `persistent_wgmma.scale_output`，**并非被 V16 缩小后的 TopK 淘汰**；
  - 同一批日志中相同配置（如 `9061`、`9067`）在 00:55→00:58 两分钟内同步变慢 6%–14%，属瞬时 GPU 频率/环境波动；
  - 空闲卡同构建 10 轮交错复测证实新 winner `69140`（`67.153 μs`）**略快于**旧 winner `9070`（`67.271 μs`），正式确认 V16 的分池/TopK/中位数策略无退化，V17–V18 全程保留。

### 3.6 V17：硬件剖析驱动的四大内核突破与精准收敛

通过 `torch.profiler` 与 `ncu` 逐项剖析落后 shape 与 vLLM CUTLASS 的底层差异，定位并解决了四大核心硬件瓶颈：

1. **`M = 128` 深度流水突破（`Stages = 6..9`，单点提速 +6%–7.7%）**：
   - `torch.profiler` 发现 CUTLASS 在 `M=128` 上采用 `64×128×128, Cluster 2×1×1, Pingpong, Stages=9`（225 KiB SMEM），而此前 `PingpongStorage` 硬限制在 `Stages ≤ 6`（浪费 83 KiB SMEM），且 `persistent_seed_candidates()` 在非 persistent WGMMA 选 `tma_store=0` 时直接漏掉了 `TileM=64` 种子。
   - **原理解释**：在 `TileM=64` 时单级流水所需 SMEM 较小，把流水深度（环形缓冲区级数 `Stages`）从 6 提到 9 可以同时在飞（in-flight）9 个 TMA 异步搬运请求，更充分地隐藏长 K 下的 HBM/L2 访存延迟。放开 `kMaxStages = 9`（新增 50M/65M/80M 无冲突 mode 编码）并强制为 `M ≥ 128` 注入 `64×128×128, Stages=6..9, out1` 种子后，`128×5120×{4096, 5120, 6400, 12800}` 从 `0.931–0.980×` 全部翻盘至 **`1.0003–1.0037×`**。
2. **释放 Hopper Uniform 流水线（`warp-uniform` `role`/`rank`，`pipe_uniform` 提升 58×）**：
   - **什么是 Hopper Uniform 流水线（Uniform Datapath / `pipe_uniform`）**：
     现代 NVIDIA GPU（Turing/Ampere/Hopper）的每个 Warp 调度器中，除了面向 32 个线程的向量执行单元（Vector ALU/FMA，使用常规 `R` 寄存器）外，还配有一条独立的**标量统一数据通路（Uniform Datapath，使用 `UR` 统一寄存器，统计指标为 `pipe_uniform`）**。凡是一个 warp 内 32 个线程**取值完全相同**的计算（如循环计数、WGMMA 矩阵描述符地址步进、Cluster `rank`、Warpgroup `role` 判断），如果编译器能静态证明它们是“warp-uniform”的，就会把这些指令卸载到独立的 `pipe_uniform` 执行，**完全不占向量 ALU/FMA 的发射槽位**，且能省下大量向量寄存器。
   - **瓶颈定位与修复**：`ncu` 剖析 `(2048, 5120, 4096)` 发现我们的 L2 命中率（89.2% vs 84.7%）与 DRAM 流量（40.9 vs 41.25 MB）均优于 CUTLASS，但 `pipe_uniform` 指令数仅 **`2.85 万`**（CUTLASS 高达 **`165.2 万`**）！原因在于 `role`（按 `threadIdx.x / 128` 计算）与 `rank`（`block_rank_in_cluster()`）虽然客观上全 warp 相同，但 NVCC 静态分析保守地认为它们可能线程分化，导致整个主循环里的 WGMMA 描述符与地址算术被迫全部落入向量 ALU/FMA 流水（指令数暴涨至 CUTLASS 的 2.88×），拖慢了 WGMMA 发射节奏。
   - 使用 `__shfl_sync(0xffffffff, ..., 0)` 将 lane 0 的 `role` 与 `rank` 显式广播给全 warp（向编译器提供强静态 uniform 证明），并消除 `wait_for_stage` 中的无用 64 位除法后，`pipe_uniform` 瞬间跃升 **58 倍至 `165.3 万`**，向量 ALU/FMA 指令数直降 **56%–63%**。
3. **Epilogue 零冗余与指令级优化（`SCALE_REGS` / `STMATRIX` / `TRYWAIT`）**：
   - **`SCALE_REGS` 寄存器预取**：移除不再读取的 `storage.a_scale_cache`/`storage.b_scale` 共享内存与多余 `NamedBarrier::sync`，改为在 `math_order.wait()` 之前用只读缓存指令 `__ldg` 将 scale 预取至寄存器，把全局访存延迟隐藏在等待屏障期间，同时腾出 SMEM 给 `Stages=9`；
   - **`STMATRIX=ON`**：启用 Hopper 原生 `stmatrix` 指令，以 warp 协同方式直接将 BF16 累加结果向量化写入 SMEM 输出缓冲（`TileN == 128` 守卫以兼容 `TileN=256`），大幅减少共享内存写指令数与 bank conflict；
   - **`TRYWAIT=ON` & `DIRECT_STAGE=ON`**：在调用阻塞式 `consumer_wait` 前先用轻量级 `consumer_try_wait` 探测数据是否已就绪（已就绪则直接跳过阻塞检查），并减少 stage 索引间接查表。
4. **精准收敛（修复两处全量回归）**：
   - **Cluster4/8 Multicast 分流**：消融证实 `CLUSTER_FULL_B_MULTICAST=ON`（单 CTA 发整块 B 广播）在 `ClusterM=4` 上造成 `M=4096` 退化 5%–8%；将其限定为仅 `ClusterM ≥ 8` 生效，`ClusterM=4` 恢复 4-rank 分布式 B multicast（4 个 CTA 各负责搬 1/4 块 B 并互相广播，摊平 TMA 发射压力），使 `(4096, 24576, 4096)` 飙升至 **`1.143×`**、`(4096, 25600, 5120)` 升至 **`1.084×`**。
   - **保护小中 M 非 persistent 路径**：将非 persistent WGMMA（`M=32/64`）保持在简洁实现，避免引入 persistent 相关额外开销。

### 3.7 V18（最新推荐库）：定向攻关剩余落后 Shape（守卫式 2D L2 Swizzle、小中 M 预取、守卫式 `Raster` 混合调度与决赛多样性）

针对 V17 全量 288 项中仅剩的少量落后项（6 项 `< 0.99×`，18 项在 `0.9908×–0.9998×`），在 `mygemm/v18`（`latest -> v18`，25/25 单元测试通过）中整合了四项经过消融验证的定向优化：

1. **`M ≥ 8192 && N ≥ 12800` 守卫式 2D L2 Tile Swizzle（`G=8`）**：
   - **什么是 2D L2 Tile Swizzle**：
     当 `M` 和 `N` 同时极大（例如 `8192 × 25600`，共 `64 × 200 = 12800` 个输出 tile）时，132 个常驻 CTA 如果按普通行主序（扫完一整行 200 个 N tile 再换行）或列主序遍历，同一波次内 CTA 跨度极宽，所需的 A 块或 B 块总容量远超 H100 的 **50 MB L2 Cache**，导致刚读进 L2 的数据在被下一个 tile 复用前就被驱逐（L2 Cache Thrashing）。
     **2D L2 Swizzle（条带宽度 `kSwizzleG = 8`）** 把整个输出矩阵按列切成宽 8 个 tile（即 `8 × 128 = 1024` 列）的竖直条带，在每个条带内沿 M 方向优先走完 `m_groups × 8` 个块后再切入下一条带。这样任意时刻活跃的 132 个 CTA 只集中在很窄的 N 窗口内，**同一批 A 块和 B 块可以同时驻留在 50 MB L2 中被高概率命中**。
   - **守卫条件**：通过消融确认 2D Swizzle 仅在超大矩阵（`m_tiles >= 64 && n_tiles >= 100`，即 `M ≥ 8192 && N ≥ 12800`）时净收益显著（该区间 3/3 项提速 +2.7%–7.0%），而在中小 N 下反而可能打乱均衡，因此用精确守卫限定生效范围，并清理了 `ClusterM=4` 配置名后缀。
2. **非 persistent `64×64×256` 全面优化（针对 `M=32/64`）**：
   - 消除 producer/consumer 循环中的 `% Stages`/`/ Stages` 整数除法（改为无分支环形计数器）；剥离首 K 块省去初次判断；在 `warpgroup_wait<0>()` 等待矩阵乘完成前，用 `__ldg` 提前预取 `SFA`（2 个 float）与 64-bit 向量化 `float2` `SFB`；将 `cp.async.bulk.wait_group 0` 精确放宽为 `wait_group.read 0`（只需等共享内存读取完成即可复用缓冲）；新增 `M ≤ 32` 半-epilogue 提前跳过快路径（`has_valid_m` 跳过下半 32 行无效写回）。单点消融 6/6 全胜（+0.12–0.29 μs），全矩阵校验通过，推动全量 `M=64` 实现 **12/12（100%）全胜**、`M=32` 达 **11/12（91.7%）**。
3. **守卫式 `Raster` 满波相邻 + 尾波 Grid-Stride 混合调度与 Pingpong 主循环清理（针对 `M≥1024`）**：
   - **原理解释**：在 `Raster=true`（行优先遍历）的满波阶段，让同一 CTA 内的两个 Consumer 连续处理相邻的一对输出 tile（`wave_base + 2*first_pair + wg`），提高空间局部性；到最后一个不满整波的尾波时自动切回 Grid-Stride 调度（`round_base + wg * pair_stride`）保证负载均衡。
   - **窄 N 守卫（`m_tiles < 32 || n_tiles >= 64`）**：全量回归定位到在大 M 窄 N（`M ≥ 4096` 且 `N ≤ 6144`）下满波相邻调度会加大跨步、破坏 L2 B 块复用（导致 `8192×5120×2048` 等退化 5%–8.8%）。加入 `(m_tiles < 32 || n_tiles >= 64)` 守卫后，既保留了 `M=2048/3072` 和宽 N（`N ≥ 8192`）的显著提速，又完全修复了大 M 窄 N 的退化；同时外提 `ScaleOut::One`、加 `#pragma unroll 1` 并消除 `Clustered && CUTLASS_PIPELINE` 热循环内无用的 64 位 `sequence` 计算。
4. **Autotune 决赛多样性与大 M 热稳态预热（针对 `M=4096/8192`）**：
   - 详见 3.5 节对照表：放宽 `persistent_wgmma` 后两阶段 TopK 至 `6/6`、`stage 5` 去重等价 `a_scale_policy`、`select_final_candidates()` 剔除慢 `> 2×` 的 `warp_mma` 并按 `(cluster_m, is_raster)` 保送多样性，且在 `M ≥ 4096`（`M ≥ 8192` 加强为 3 轮）前增加热稳态预热，彻底解决大 M 下高/低功耗配置因温差导致的决赛误选问题。

---

## 4. 与 vLLM CUTLASS 的硬件剖析对照

### 4.1 `torch.profiler` 启动几何对照

| 代表 Shape | vLLM CUTLASS 实际配置 | V17 最优配置 | 关键差异 |
|---|---|---|---|
| `32×5120×6400` | `64×64×256`, Cluster `1×8×1`, P6, 256T, 58 regs | `64×64×256`, 非 persistent P5/P6, 160T | 延迟差距 `< 0.7%` |
| `64×5120×12800` | `64×64×256`, Cluster `1×1×1`, P6, 256T, 58 regs | `64×64×256`, 非 persistent P6, 160T | 延迟差距 `< 0.6%` |
| `128×5120×12800` | `64×128×128`, Cluster `2×1×1`, Pingpong, **P9**, 225 KiB | `64×128×128`, Cluster `2×1×1`, Pingpong, **P9**, 224 KiB | V17 追平并反超 |
| `2048×5120×4096` | `128×128×128`, Cluster `2×1×1`, Pingpong, P6, 384T, 168 regs | `128×128×128`, Cluster `2×1×1`, Pingpong, P5/P6, 384T, 168 regs | 架构完全对齐 |
| `4096×24576×4096` | `128×128×128`, Cluster `2×1×1`, Pingpong, P6 | `128×128×128`, **Cluster `4×1×1`**（4-rank 分布式 B multicast） | V17 领先 **+8.7%–14.3%** |

### 4.2 `ncu` 流水线与指令效率对照（`2048×5120×4096`, `128×128×128` P6 Cluster2）

| 硬件指标（`ncu`） | 优化前（V16，无 `warp-uniform`） | 优化后（V17 `warp-uniform`） | vLLM CUTLASS |
|---|---:|---:|---:|
| `smsp__inst_executed_pipe_uniform.sum` | 28,524 | **1,653,180（+58×）** | 1,651,556 |
| `smsp__inst_executed_pipe_alu.sum` | 5,189,422 | **2,254,817（-56.5%）** | 1,799,023 |
| `smsp__inst_executed_pipe_fma.sum` | 3,617,836 | **1,327,844（-63.3%）** | 1,255,026 |
| `smsp__inst_executed_pipe_tensor.sum` | 655,360 | 655,360 | 655,360 |
| `sm__pipe_tensor_cycles_active` | 77.97% | **80.17%** | 81.07% |
| `lts__t_sector_hit_rate.pct` | 88.99% | **88.99%** | 86.94% |

---

## 5. V18 全量 288-shape 同轮性能明细（vs vLLM CUTLASS & V17）

数据源：`/home/gehongyu/mygemm_h100_ab/mygemm/v18/results/v18-full288-20261214-174309/paired_vs_cutlass_288.csv`（对应完整 288-shape 吞吐/加速比/延迟工作簿见 [V18_vs_CUTLASS.xlsx](../results/性能对照/V18_vs_CUTLASS.xlsx)；复用 V17 192 组 `M≤16` 最优配置 + 复测 `8192×24576×4096` + V18 重调 95 组 `M≥32` 合并编译统一库 `libmygemm_latest.so`，288 项全量 10 轮 × 20 次同轮交错实测；路线分布：`smallm_wgmma_transpose` 187、`wgmma` 94、`warp_mma` 7）。

| M 档位 | Shape 数 | V17 胜出 / 几何平均 | V18 胜出数 | V18 胜率 | V18 几何平均 | 最低 | 最高 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1..16` | 192 | 192 (1.0584×) | **192** | **100.0%** | **1.0664×** | 1.0287× | 1.1394× |
| `32` | 12 | 9 (1.0072×) | **11** | **91.7%** | **1.0138×** | **0.9925×** | 1.0419× |
| `64` | 12 | 9 (1.0084×) | **12** | **100.0%** | **1.0167×** | **1.0025×** | 1.0441× |
| `128` | 12 | 10 (1.0344×) | **11** | **91.7%** | **1.0401×** | **0.9980×** | 1.1552× |
| `1024` | 12 | 9 (1.0420×) | 9 | 75.0% | **1.0458×** | 0.9890× | 1.1000× |
| `2048` | 12 | 6 (1.0203×) | **8** | **66.7%** | **1.0268×** | 0.9888× | 1.0987× |
| `3072` | 12 | 12 (1.1022×) | **12** | **100.0%** | **1.1085×** | **1.0219×** | **1.1996×** |
| `4096` | 12 | 9 (1.0459×) | **11** | **91.7%** | **1.0601×** | **0.9938×** | 1.1142× |
| `8192` | 12 | 8 (1.0131×) | **10** | **83.3%** | **1.0210×** | **0.9752×** | 1.0909× |
| **全量合计** | **288** | **264 (1.0501×)** | **276** | **95.8%** | **1.0579×** | **0.9752×** | **1.1996×** |

- **显著跃升亮点**：
  - 全量胜率由 V17 的 `264 / 288 (91.7%)` 跃升至 **`276 / 288 (95.8%)`**（净增 **+12 项胜出**，`M ≥ 32` 胜率由 `75.0%` 升至 **`87.5%`**），全量几何平均由 `1.0501×` 升至 **`1.0579×`**，全量最低值由 `0.9476×` 跃升至 **`0.9752×`**，创全版本新高；
  - **`M = 4096`** 达 **11/12（91.7%）** 胜出且最低值 **`0.9938×`**（清零全部 `< 0.99×` 项）；**`M = 8192`** 达 **10/12（83.3%）** 胜出（几何平均 **`1.0210×`**，其中 3 项易受连续 700W 积热降频影响的 `M=8192` shape 经独立降温 5s 同轮复测：`8192×5120×12800` **`1.0481×`**、`8192×4096×12288` **`0.9752×`**、`8192×24576×4096` **`0.9789×`**）；
  - `M = 32..128`（36 项）达 **34 / 36（94.4%）** 胜出，`M = 64` 与 `M = 3072` 实现 **12/12 全胜**。
- **剩余 12 项 `< 1.00×` 收敛情况**：
  - **`≥ 0.99×` 达 284/288（98.6%）**，**`≥ 0.98×` 达 286/288（99.3%）**；
  - 全量 288 项中低于 `0.98×` 的**仅剩 2 项**且均在 `0.975×` 以上（`8192×4096×12288` `0.9752×`、`8192×24576×4096` `0.9789×`）。

---

## 6. 核心工程经验与后续规划

1. **先 Profile 再写代码**：`torch.profiler`（定位 CUTLASS 真实 tile/stages/grid）与 `ncu`（定位 `pipe_uniform` 58× 差距）直接带来了 V17–V18 的决定性突破，远胜盲目调微参数。
2. **局部子集优化必须经过全量回归检验**：`ClusterM=4` 启用 full-B multicast 在 31 项子集上略优，却在 288 项全量的 `M=4096` 上导致 5%–8% 退化；按 `ClusterM=4` 分布式 vs `ClusterM≥8` full-B 分流才是最优解。
3. **同轮交错与热稳态预热是性能结论的底线**：跨批次对比极易受 H100 热功耗/boost 频率波动干扰（如 V16 `(2048, 5120, 4096)` 的 5.76% 假退化与大 M 下 `warp_mma` 冷却 GPU 导致的决赛误选）。
4. **后续规划**：
   - 当前生产部署可直接采用已完成 288/288 同轮验证的 **V18** 统一库（`mygemm/v18/results/v18-full288-20261214-174309/final_codegen_288/cmake/libmygemm_latest.so`，`276/288 = 95.8%` 胜出，`286/288 = 99.3% ≥ 0.98×`，几何平均 `1.0579×`）；
   - 如有生产部署需求，在统一库之上补充基于 `(M, N, K)` 查表的自动 runtime dispatcher，并补充全矩阵逐元素正确性回归测试；
   - 针对剩余 5 项 `< 0.98×` 的大 M 长 K shape（如 `4096/8192 × 4096 × 12288`、`8192 × 5120 × 12800`），可进一步探索通用 Stream-K / 细粒度热稳态调优；长期研究方向为 W4A8 / FP8 混合精度内核。
