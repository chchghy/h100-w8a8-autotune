# H100 W8A8 Per-Channel GEMM：从母版到 V18 的 Kernel 优化路线与 Autotune 机制总结

> **对照源码基线**：母版 `/home/gehongyu/mygemm_h100_ab/mygemm/v1`（`original -> v1`） vs 最新版 `/home/gehongyu/mygemm_h100_ab/mygemm/v18`（`latest -> v18`）  
> **目标硬件**：NVIDIA H100 80GB HBM3（SM90a，132 SM，50 MB L2，227 KiB/SM opt-in SMEM，3.35 TB/s HBM3，700W TDP）  
> **最终实测达成**：全量 288-shape（12 组 `(N, K)` × 24 个 `M`）同轮配对测试中，**276 / 288（95.8%）快于 vLLM CUTLASS**，**286 / 288（99.3%）≥ 0.98×**，全量几何平均加速比 **`1.0579×`**（区间 `0.9752×–1.1996×`）。

---

## 一、算子定义与母版（Original / V1）瓶颈诊断

### 1.1 算子语义与物理布局

目标算子为大模型推理中已量化激活与权重的 **Per-Channel W8A8 GEMM**：

$$C[m, n] = \mathrm{BF16}\!\left(\left(\mathrm{float}\!\left(\sum_{k=0}^{K-1} A[m, k] \cdot B[n, k]\right) \cdot \mathrm{SFA}[m]\right) \cdot \mathrm{SFB}[n]\right)$$

- **`A`**：`INT8 [M, K]` 行主序连续（激活，`M` 覆盖 Decode `1..16` 到 Prefill `32..8192`）；
- **`B`**：`INT8 [N, K]` 行主序存储（权重，传入 GEMM 等效逻辑 `[K, N]` 列主序，天然契合 Tensor Core `TN` 布局）；
- **`SFA` / `SFB`**：`FP32 [M]` / `FP32 [N]` 行列逐通道缩放因子；
- **`C`**：`BF16 [M, N]` 行主序输出（无 bias、无 zero-point）。

### 1.2 母版（`v1/mygemm/int8_gemm.cuh`）执行链路与 H100 瓶颈

母版是一套面向 Ampere 时代设计的**纯 Warp 级 MMA 模板核函数**，其完整执行链路如下：

```cpp
// [母版 v1/mygemm/int8_gemm.cuh 核心热循环摘录]
float C_acc[M_MMA_COUNT][N_MMA_COUNT][C_ELEMS_PER_MMA] = {}; // 长期驻留的 FP32 累加器
for (uint32_t tile = 0; tile < tile_count; ++tile) {
    if (tile + 1 < tile_count) prefetch(tile + 1, next_buffer); // 每线程 4B cp.async 双缓冲
    for (uint32_t k_base = 0; k_base < K_SLICE_SIZE; k_base += 128) {
        int32_t C_partial[M_MMA_COUNT][N_MMA_COUNT][C_ELEMS_PER_MMA] = {};
        for (uint32_t step = 0; step < 128; step += 16) {
            // 1. 标量计算共享内存偏移并逐 4B 读入寄存器
            a_frag[i] = *reinterpret_cast<uint32_t const*>(a_smem + row * Shared::A_STRIDE + k_col);
            b_frag[j] = *reinterpret_cast<uint32_t const*>(b_smem + row * Shared::B_STRIDE + k_col);
            // 2. Warp 级 m8n8k16 指令
            mma_s8(C_partial[i][j], a_frag[i], b_frag[j]); // mma.sync.aligned.m8n8k16
        }
        // 3. 热循环内每 128-K 强制做一次 INT32 -> FP32 转换并累加！
        C_acc[i][j][v] += static_cast<float>(C_partial[i][j][v]);
    }
    wait_async_loads(); // cp.async.wait_group 0 + __syncthreads() 全 CTA 硬同步
}
```

将母版放到 H100（SM90a）上审视，存在 **6 处代际与微架构瓶颈**：

| 维度 | 母版（V1 `int8_gemm.cuh`） | H100 上的核心瓶颈 | V18 最新架构演进落点 |
|---|---|---|---|
| **数据搬运** | 线程级 **4B `cp.async`** + 双缓冲 | 大量线程耗费在地址算术与边界谓词上，流水仅 2 级，掩盖不了 HBM3 延迟 | **单线程 TMA 2D 异步块搬运** + **5~9 级深流水** + **Cluster B Multicast** |
| **片段加载 & 计算** | 32-bit 标量读 SMEM + **`mma.sync.m8n8k16`** | 指令粒度太碎，且操作数必须先从 SMEM 搬进寄存器，吃不到 Hopper Tensor Core 峰值 | **128 线程 Warpgroup `wgmma.mma_async`（`64×N×32`）直接消费 SMEM 描述符** |
| **热循环累加** | 每 128-K **INT32 → FP32 转换累加** | 热循环内混入大量 `I2F` 与 `FADD` 向量指令，抢占发射槽并翻倍寄存器压力 | **全 K 纯 INT32 寄存器累加**（仅在 Epilogue 做一次 FP32 缩放转换） |
| **同步与角色分工** | 全线程同构 + 每 tile `__syncthreads()` | 搬运、计算、写回串行锁步，Epilogue 期间 Tensor Core 完全停摆 | **Warp-Specialized 384T Persistent Pingpong**（1 Producer + 2 Consumer 错峰隐藏 Epilogue） |
| **小 M 适配** | 靠 `K_slice` / `K_split` 强行拆 K + Workspace 二次规约 | 启动两次 Kernel + 全局显存读写中间 FP32，无法吃满 HBM3 带宽 | **Host 侧互换 TMA 描述符算 `Cᵀ = B × Aᵀ`（`64×8/16×256`）**，单核零拷贝直出 |
| **指令通路与缓存** | 常规向量指令 + 静态 2D Grid | WGMMA 描述符算术挤占向量 ALU；大矩阵遍历触发 50 MB L2 颠簸与尾波空转 | **`__shfl_sync` 解锁 `pipe_uniform`（+58×）** + **尾波 Grid-Stride** + **守卫式混合 Raster & 2D L2 Swizzle** |

---

## 二、H100 W8A8 GEMM Kernel 优化路线（按执行链路顺序展开）

下面从 Kernel 视角，按**“单核计算与搬运提纯 → 小/中小 M 特化破局 → 中大 M 常驻乒乓与集群调度 → 指令通路与 Epilogue 极致收口”**的顺序展开 8 个核心优化点。

### 2.1 Warp MMA 路线提纯：全 K INT32 累加、单 Slice 直写与 `m16n8k32`

在切入 Hopper 原生指令前，首先修复了母版 Warp MMA 内核的三大低效点（该演进版作为 `v18/warp/mygemm/int8_gemm.cuh` 保留，负责特定极小 M 或超长 K Split-K 兜底）：

1. **把类型转换彻底移出 K 热循环**：
   INT8 单项最坏乘积为 $(-128)\times(-128)=16384$，INT32 在 $K \le \lfloor(2^{31}-1)/16384\rfloor = 131071$ 内**绝无溢出风险**（本基准最大 $K=12800$）。因此编译期通过 `SAFE_INT32_ACCUM` 直接用 `int32_t C_acc` 跑完整个 K 循环，彻底砍掉热循环内的 `I2F` 和 `FADD`。
2. **搬运与指令粒度翻倍**：
   对齐输入切换为每线程 **16B `cp.async`**（搬运指令数减至 1/4）；计算切换为 **`ldmatrix.sync.aligned.m8n8.x4/x2`** 向量化加载片段 + **`mma.sync.aligned.m16n8k32`**（单条指令吞吐较 `m8n8k16` 提升 4 倍），并配合 `__launch_bounds__` 约束寄存器预算。
3. **单 Slice 免 SMEM 周转直写**：
   母版即使在 `K_SLICE_COUNT == 1`（无需跨 Warp 求和）时也先把结果写入 SMEM 再读出写全局内存；新版在 `K_SLICE_COUNT == 1` 时直接由线程寄存器乘上 `SFA/SFB` 并以 `__nv_bfloat162` 向量化直写全局 `C`。

```cpp
// [V18 warp/mygemm/int8_gemm.cuh：编译期安全 INT32 全 K 累加 + m16n8k32]
using Accumulator = std::conditional_t<SAFE_INT32_ACCUM, int32_t, float>;
Accumulator C_acc[M_MMA_COUNT][N_MMA_COUNT][C_ELEMS_PER_MMA] = {};
// 热循环内仅执行 ldmatrix + mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32，零浮点指令
```

---

### 2.2 计算与搬运跨代跃迁：Hopper WGMMA + TMA 2D 异步多级流水

要触及 H100 INT8 Tensor Core 的真实上限，必须从 Ampere 编程模型切换到 **Hopper SM90a 原生双引擎（TMA + WGMMA）**：

1. **TMA（Tensor Memory Accelerator）硬件二维块搬运（`native_sm90_tma.cuh`）**：
   - 在 Host 侧通过 `cuTensorMapEncodeTiled` 将 `A`、`B`、`C` 编码为 `CUtensorMap`（采用 **128B Swizzle `CU_TENSOR_MAP_SWIZZLE_128B`** 消除后续矩阵乘与写回的 Shared Memory Bank Conflict，同时硬件自动处理越界补零）。
   - 在 Device 侧只需 **1 个线程（Leader Thread）** 发射 `SM90_TMA_LOAD_2D::copy`，TMA 硬件单元即可独立在后台完成整块二维子矩阵从 HBM 到 SMEM 的搬运，彻底解放计算线程的地址计算与谓词寄存器。
   - 同步由全线程 `__syncthreads()` 升级为基于**到达字节数**的硬件异步事务屏障 `ClusterTransactionBarrier`（`arrive_and_expect_tx((TileM + TileN) * TileK)`），字节到齐即自动翻转 `phase` 唤醒消费者。
2. **Warpgroup WGMMA（`SM90_64x*x32_S32S8S8_SS_TN`）异步矩阵乘**：
   - 4 个连续 Warp（128 线程）组成一个 **Warpgroup** 协同发射 `wgmma.mma_async`。
   - **`SS` 模式省去寄存器中转**：`A` 和 `B` 两个操作数**均直接由 Tensor Core 通过 SMEM 描述符从共享内存读取**，完全省去了 `ldmatrix` 指令及 A/B 片段占用的数十个通用寄存器，省下的寄存器全部用于扩大累加器 Tile（如 `128×128` 或 `64×256`）。
   - **流水重叠控制**：通过 `warpgroup_arrive() → cute::gemm() → warpgroup_commit_batch() → warpgroup_wait<1>()`，允许当前批次 WGMMA 在后台异步执行的同时保留 1 批在途（in-flight），紧接着提前释放上一级 SMEM 槽位供 Producer 预取。

---

### 2.3 小 M（`M = 1..16`）访存破局：Host 侧 TMA 描述符互换计算 `Cᵀ = B × Aᵀ`

- **硬件矛盾**：
  大模型 Decode 阶段 `M = 1..16`，属于极度 **Memory-Bound（权重访存带宽受限）** 场景。若直接走正向 WGMMA，硬件指令要求左操作数行维度 **`TileM` 至少为 64**——当 `M = 1` 时，64 行中有 63 行是无效零填充（有效算力利用率仅 `1/64 = 1.56%`）；而若退回 `warp_mma`，虽然 `TileM = 8/16` 紧凑，却用不上 TMA 硬件搬运和 WGMMA 直读 SMEM，吃不满 H100 3.35 TB/s 的 HBM3 带宽。
- **零拷贝转置破局（`native_sm90_int8.cu`）**：
  虽然 WGMMA 左操作数必须 `TileM = 64`，但右操作数的列维度 `TileN` 支持窄步长（最小 **8 或 16**）。利用恒等式 $C^T = (A \cdot B^T)^T = B \cdot A^T$：
  1. **Host 侧仅用 4 行代码互换 `a_map` / `b_map` 绑定对象**（零显存物理转置！）：把行数巨大的权重 `B [N, K]` 作为左操作数喂给 `TileM = 64`（100% 满载无浪费），把行数极少的激活 `A [M, K]` 作为右操作数喂给 `TileN = 8`（当 `M ≤ 8`）或 `TileN = 16`（当 `9 ≤ M ≤ 16`），配合 `TileK = 256, Stages = 5..6` 深流水吃满 HBM3 带宽；
  2. **Epilogue 仅用 2 行代码互换写出行列坐标**，乘上对应 `SFA[global_m] * SFB[global_n]` 后直接写回原行主序 `C[M, N]`。

```cpp
// [V18 native_sm90_int8.cu：Host 侧零拷贝互换 TMA 描述符角色]
if constexpr (TransposeOutput) {
    a_map = native_tensor_map_runtime<TileM, TmaTensor::A>(b, static_cast<uint64_t>(n), k); // B -> 64行满载
    b_map = native_tensor_map_runtime<TileN, TmaTensor::B>(a, static_cast<uint64_t>(m), k); // A -> 8/16窄列
}

// [V18 native_sm90_int8.cu：Epilogue 坐标映射直写原矩阵 C[M, N]]
int const global_m = TransposeOutput ? n_start + local_n : m_start + local_m;
int const global_n = TransposeOutput ? m_start + local_m : n_start + local_n;
```

> **成效**：在 `M = 1..16` 的全部 192 个 shape 中，该路线赢下 187 个（其余 5 个由 `warp_mma` 补齐），实现 **192 / 192（100.0%）全胜 vLLM CUTLASS**，几何平均 **`1.0664×`**。

---

### 2.4 中小 M（`M = 32..64`）非 Persistent 单 Tile 极致削峰

当 `M = 32` 或 `64` 时，总输出 Tile 数适中（如 `N = 5120` 按 `64×64` 切分为 80 个 CTA，恰好一轮铺满 GPU），启动 384 线程 Persistent Pingpong 的初始化与 Cluster 同步开销反而偏重；此时最优形态是 **160 线程（1 个 Producer Warp + 1 个 128T Consumer Warpgroup）的非 Persistent `64×64×256` TMA+WGMMA 内核**。

由于单核总耗时仅 **14~35 μs**，每 `0.15 μs` 的微架构开销都直接决定胜负。V18 对该路径实施了 5 项指令级削峰（`native_sm90_int8.cu`）：

1. **消除热循环整数除法/取模**：将原本每步计算的 `tile % Stages` 和 `(tile / Stages) & 1` 替换为无分支环形递增计数器（`if (++stage == Stages) { stage = 0; phase ^= 1; }`）；
2. **剥离首 K 块（Peeled Prologue）**：将 `tile = 0`（需 `ScaleOut::Zero` 清零累加器）剥离到主循环外，使 `tile = 1 .. tiles_k-1` 热循环恒定使用 `ScaleOut::One` 且无 `if (tile > 0)` 分支；
3. **在 `warpgroup_wait<0>()` 之前预取 Scale**：利用最后一批 WGMMA 仍在后台执行的等待窗口，提前通过只读缓存 `__ldg` 预取 2 个 `SFA` 与 8 对 64-bit 向量化 `float2 SFB` 到寄存器；
4. **`M ≤ 32` 半 Epilogue 提前跳过（`has_valid_m`）**：`TileM = 64` 处理 `M = 32` 时下半块 32 行恒越界，线程在进入 Scale 预取和 Epilogue 前一次性判定 `has_valid_m`，无效半区的 Warp 直接跳过全部访存与转换；
5. **放宽 TMA Store 等待语义**：将 `cp.async.bulk.wait_group 0` 改为 `cp.async.bulk.wait_group.read 0`（只需 TMA 硬件读完 SMEM 缓冲即可安全退出/复用，无需等待远端 HBM 落盘确认）。

```cpp
// [V18 native_sm90_int8.cu：在 warpgroup_wait<0>() 前重叠预取 Scale + M<=32 半区跳过]
bool const has_valid_m = !kPrefetchScaleRegs
    || (m_start + cute::get<0>(thread_identity(0)) < M)
    || (m_start + cute::get<0>(thread_identity(2)) < M);
if constexpr (kPrefetchScaleRegs) {
    if (has_valid_m) {
        for (int r = 0; r < 2; ++r) scale_a_reg[r] = gm < M ? __ldg(SFA + gm) : 0.0f;
        for (int c = 0; c < 8; ++c) scale_b_reg[c] = __ldg(reinterpret_cast<float2 const*>(SFB + gn));
    }
}
cute::warpgroup_wait<0>(); // Scale 全局访存延迟被完美隐藏在等待最后一批 WGMMA 完成的窗口内
```

> **成效**：推动 V18 在 `M = 64` 实现 **12 / 12（100.0%）全胜**，`M = 32` 达 **11 / 12（91.7%）胜出**。

---

### 2.5 中大 M（`M ≥ 128`）主力架构：384 线程 Persistent Pingpong、深度流水（`Stages = 5..9`）与宽 Tile

进入 `M ≥ 128` 计算密集区后，输出 Tile 数量远超 H100 的 132 个 SM，内核全面切换至 **`native_sm90_pingpong_device.cuh` 常驻乒乓架构**：

1. **常驻网格（Persistent Kernel）+ 动态寄存器重分配**：
   - 仅启动固定数量（`≤ 132`，按 Cluster 大小向下对齐）的常驻 CTA 循环认领输出 Tile，消除波次重建开销。
   - **384 线程异步分工**：Warpgroup 0（线程 `0..127`）为 **Producer**，一进入内核立刻调用 `cutlass::arch::warpgroup_reg_dealloc<40>()` 主动归还寄存器给同 SM 的计算线程，仅由 `threadIdx.x == 0` 持续发射 TMA Load；Warpgroup 1 与 Warpgroup 2（各 128 线程）为 **双 Consumer**，持有充足寄存器运行 `128×128` 累加器（最高 168 regs/thread）。
2. **Pingpong 双消费者错峰流水（`MathOrderBarrier`）**：
   - 两个 Consumer 各自独立计算不同的输出 Tile，通过硬件有序屏障 `MathOrderBarrier` 严格错开相位：
     - 当 **Consumer 0** 独占 Tensor Core 跑当前 Tile 的 K 维 WGMMA 主循环时，**Consumer 1** 并发执行上一 Tile 的 Epilogue（缩放、BF16 转换、`stmatrix`、TMA Store）；
     - Consumer 0 主循环一结束立刻调 `math_order.arrive()` 放行 Consumer 1 进入 Tensor Core，自己则在进入 Epilogue 前调 `math_order.wait()`。
   - 由此实现 **Tensor Core 计算与 Epilogue 写回 100% 跨 Tile 重叠**。
3. **榨干 227 KiB SMEM 的 9 级超深流水（`Stages = 6..9`）与宽输出 Tile（`TileN = 256`）**：
   - **`M = 128` 的 `Stages = 9` 突破**：`M = 128` 时若用 `TileM = 128`，全矩阵仅一行 Tile，并行度减半；改用 `TileM = 64, TileN = 128, TileK = 128` 后，单级 SMEM 仅占 `(64+128)*128 = 24 KiB`。V17 将流水级数上限从 6 放开到 **`kMaxStages = 9`**（9 × 24 KiB + 输出缓冲 ≈ **224 KiB**，贴满 H100 227 KiB 上限），允许 9 级 TMA 请求同时在飞，使 `M = 128` 胜率跃升至 **11 / 12（91.7%）**。
   - **宽 N 场景的 `64×256×128` 宽 Tile**：针对 `N ≥ 5120`，扩展 `TileN = 256` 模板通路，使加载进 SMEM 的每块 A 数据在片上参与 2 倍列数的乘加，提升宽矩阵下的算术强度。

---

### 2.6 Cluster 级权重共享与两级 Tile 调度：B Multicast、尾波 Grid-Stride、混合 Raster 与 2D L2 Swizzle

在大矩阵下，决定能否击败 CUTLASS 的关键是 **HBM/L2 带宽利用率** 与 **尾波负载均衡**。V18 构建了四层协同调度体系：

1. **多级 Thread Block Cluster（`ClusterM = 2 / 4 / 8 / 16`）与分流式 TMA B Multicast**：
   - 沿 M 方向将 `ClusterM` 个相邻 CTA 编为一个硬件 Cluster（`ClusterM = 16` 开启 `cudaFuncAttributeNonPortableClusterSizeAllowed`）：它们处理不同的 A 行块，但消费**完全相同的 B 权重块**。
   - **关键分流优化（`ClusterM = 4` vs `ClusterM ≥ 8`）**：全量消融发现，若所有 Cluster 都由单个 CTA 搬整块 B 再广播（`FULL_B_MULTICAST`），在 `ClusterM = 4`、`M = 4096` 时会造成单 CTA TMA 发射瓶颈（退化 5%–8%）。因此 V17–V18 实施精准分流：**`ClusterM = 4` 采用 4-rank 分布式 Multicast**（4 个 CTA 各搬 1/4 块 B 并向组内广播，均摊发射压力，使 `4096×24576×4096` 领先 CUTLASS 达 `+14.3%`）；**`ClusterM = 8 / 16` 采用 Full-B Multicast**，将权重读取流量压缩至 `1/8` 乃至 `1/16`。
2. **独立 Consumer 尾波 Grid-Stride 调度（单项最大调度收益 `+9.5%~13.9%`）**：
   - 早期 Pingpong 以“一对输出 Tile”为单位绑定给同一个 CTA 的两个 Consumer；当最后一轮剩余 Tile 为奇数或不满一整波时，部分 Consumer 被迫空等配对。
   - 改为 `MYGEMM_NATIVE_PINGPONG_GRID_STRIDE` 后，每个 Consumer 按 `round_base + wg * pair_stride` 独立以 `total_jobs` 为界跨步认领单块任务，彻底消灭尾波凑对等待。
3. **守卫式 `Raster` 满波相邻 + 尾波 Grid-Stride 混合调度**：
   - 在 `Raster = true` 的**满波阶段**，若满足守卫 `(m_tiles < 32 || n_tiles >= 64)`，让同一 CTA 内的两个 Consumer 连续认领空间相邻的一对任务（`wave_base + 2 * first_pair + wg`）以强化局部性，到**最后一轮尾波**自动切回 `round_base + wg * pair_stride` 保持均衡；
   - 而在大 M 窄 N（`m_tiles >= 32 && n_tiles < 64`，即 `M ≥ 4096, N ≤ 6144`）区间，该守卫自动回退纯 Grid-Stride，避免相邻认领拉大波次 M 跨步而破坏 L2 中 B 块的跨 CTA 复用。
4. **守卫式 2D L2 Tile Swizzle（`kSwizzleG = 8`）**：
   - 当 `M ≥ 8192 && N ≥ 12800`（`m_tiles >= 64 && n_tiles >= 100`）时，输出矩阵高达上万个 Tile，普通线性扫描会使同一时刻在飞的 A/B 工作集撑爆 50 MB L2 Cache。启用 `kSwizzleG = 8` 条带化坐标映射，将所有活跃 CTA 约束在 8 列 Tile（1024 列）宽的窄竖条内走完 M 再推进下一条带，使该超大矩阵区间稳定提速 `+2.7%~7.0%`。

```cpp
// [V18 native_sm90_pingpong_device.cuh：守卫式满波相邻 + 尾波 Grid-Stride + 2D L2 Swizzle]
// 1. 任务号分配（Producer 与 Consumer 严格镜像）：
uint64_t const wave_base = round_base - first_pair;
if constexpr (Raster && kConsumerGroups == 2) {
    if ((m_tiles < 32 || n_tiles >= 64) && wave_base + 2 * pair_stride <= total_jobs)
        job = wave_base + 2 * first_pair + static_cast<uint64_t>(wg); // 满波相邻配对
    else
        job = round_base + static_cast<uint64_t>(wg) * pair_stride;   // 尾波 / 大M窄N Grid-Stride
}
// 2. 坐标映射（超大矩阵 2D L2 Swizzle）：
if (m_tiles >= 64 && n_tiles >= 100) {
    constexpr int kSwizzleG = 8;
    uint32_t const strip_jobs = static_cast<uint32_t>(m_groups * kSwizzleG);
    uint32_t const strip = idx / strip_jobs, rem = idx - strip * strip_jobs;
    int const n_base = static_cast<int>(strip) * kSwizzleG;
    int const strip_w = (n_tiles - n_base) < kSwizzleG ? (n_tiles - n_base) : kSwizzleG;
    m_start = (static_cast<int>(rem / strip_w) * cluster_m + rank) * TileM;
    n_start = (n_base + static_cast<int>(rem % strip_w)) * TileN;
}
```

---

### 2.7 释放 Hopper 标量统一流水线（`warp-uniform` `pipe_uniform`）与主循环减负

这是通过 `ncu` 硬件计数器对比 CUTLASS 挖出的**最隐蔽但收益极高的微架构优化**：

- **病理现象**：在 `(2048, 5120, 4096)` 上，我们内核的 Tensor Core 指令数与 CUTLASS 完全一致（65.5 万条），L2 命中率甚至更高（89.0% vs 86.9%），但延迟却慢了数微秒。`ncu` 揭示我们的向量 `pipe_alu` / `pipe_fma` 指令数高达 CUTLASS 的 **2.88 倍**，而标量统一流水线 **`pipe_uniform` 仅 `2.85 万` 条（CUTLASS 为 `165.2 万` 条，相差 58 倍！）**。
- **硬件机理**：Hopper 每个 Warp 调度器配有一条独立的标量 **Uniform Datapath（UDP，使用 `UR` 统一寄存器）**。只有当编译器能**静态证明**某个变量在 Warp 32 个线程内取值完全相同时，才会把依赖它的循环计数、SMEM 阶段指针和 WGMMA 描述符算术卸载到 UDP 执行；否则全部退化为 32-lane 向量 ALU/FMA 指令，严重阻塞 WGMMA 发射。
- **两行代码破局 + 主循环精简**：
  1. 对 `warp_group_idx`（`threadIdx.x / 128`）和 Cluster `rank` 显式套一层 **`__shfl_sync(0xffffffff, ..., 0)`** 广播——虽然运行时值完全没变，却给了 NVCC 铁板钉钉的“全 Warp 同值”静态证明，`pipe_uniform` 瞬间从 `2.85 万` 飙升 **58× 至 `165.3 万`**，向量 ALU 直降 **56.5%**、向量 FMA 直降 **63.3%**，Tensor Core 活跃周期占比提升至 `80.17%`。
  2. **主循环零冗余清理**：剥离 `k_tile == 0`（`MMA_PROLOGUE`）将 `ScaleOut::One` 外提到循环外；加 `#pragma unroll 1` 阻止编译器过度展开撑爆指令缓存与寄存器；启用 `consumer_try_wait` 非阻塞探测（`TRYWAIT`）；并用 `if constexpr (!(Clustered && kUseCutlassPipeline))` 彻底剔除 CUTLASS Pipeline 模式下未使用的 64 位 `sequence` 乘加与取模。

```cpp
// [V18 native_sm90_pingpong_device.cuh：两行 __shfl_sync 解锁 58x Hopper Uniform Datapath]
int const warp_group_idx = __shfl_sync(0xffffffff, static_cast<int>(threadIdx.x / 128), 0);
int const role = warp_group_idx - 1;
int const rank = Clustered
    ? __shfl_sync(0xffffffff, static_cast<int>(cute::block_rank_in_cluster()), 0) : 0;
```

---

### 2.8 零冗余 Epilogue：`SCALE_REGS` 屏障前预取、`FullM` 快路径、`stmatrix` 与 TMA Store

当某个 Consumer 完成 K 维主循环、等待进入 Epilogue 时，V18 将 Epilogue 的每一拍开销压缩到极致：

1. **`SCALE_REGS` 屏障前寄存器预取 + 零 Scale SMEM**：
   早期版本用 SMEM 缓存 `a_scale_cache` / `b_scale`，既占数 KiB SMEM（卡死 `Stages=9`），又需要额外的 `NamedBarrier::sync`。V17–V18 改为在 `warpgroup_wait<0>()` 之后、**`math_order.wait()` 阻塞等待另一 Consumer 释放 Epilogue 之前**，直接用 `__ldg` 将本线程负责的 `SFA`（2 个 float）和 `SFB`（64-bit `float2` 向量化读取）预取到寄存器——既把全局访存延迟白白藏进了屏障等待时间，又实现了 Scale SMEM 零占用。
2. **`FullM` 编译期免边界快路径**：
   当 Host 侧检测到 `M % TileM == 0`（如 `M = 128, 1024, 2048, 3072, 4096, 8192`）时，直接分发到 `FullM = true` 模板特化实例，编译期彻底消除 Scale 加载与累加器缩放循环中的所有 `global_m < M` 谓词分支（实测在 `M=1024` 单独贡献 `+6.0%`）。
3. **Hopper `stmatrix` 向量化写 SMEM + 双缓冲 TMA Store**：
   通过 `__floats2bfloat162_rn` 成对转换为 BF16 后，调用 CuTe 封装的 Hopper 原生 **`SM90_U32x4_STSM_N`（`stmatrix.sync.aligned.m8n8.x4.shared.b16`）** 协同写入 128B-Swizzled 输出 SMEM（按 32 列切 chunk，支持 `OutputStages = 1 / 2` 单双输出缓冲搜索），随后由 Leader 线程经 `fence.proxy.async.shared::cta` 发射 **`SM90_TMA_STORE_2D`** 异步写回 HBM，并以 `cp.async.bulk.wait_group.read` 实现最小粒度流水复用。

---

## 三、结构化分阶段 Autotune 机制详解（母版 vs V18）

在 H100 上，单靠一套固定超参绝无可能同时统治 `M = 1`（十几微秒纯带宽受限）和 `M = 8192`（上千微秒撞 700W 功耗墙）。项目从母版简陋的单路线脚本演进为 V18（`latest_tuning.py` + `bench_full_ab.py`）的**多路线分池、单维度渐进、抗热噪结构化调优系统**。

### 3.1 母版 Autotune 与 V18 Autotune 的架构代差

| 机制维度 | 母版（`v1/mygemm/scripts/autotune.sh` + `toolkit.py`） | V18（`latest_tuning.py` + `bench_full_ab.py`） |
|---|---|---|
| **搜索算子空间** | 仅单一 `warp_mma` 模板空间 | **6 大异构 Kernel Family** 同场竞技，自动生成 C++ 桥接与统一 `.so` |
| **候选池管理** | 单一全局文本文件混排截断（Top 60） | **6 Family 独立父池（每池 `RETAIN = 30`）**，彻底杜绝跨路线名额挤占 |
| **多 M 编译策略** | 每次全量生成大量 `.cu` 独立编译 | 同一 `(N, K)` 下 **跨所有 M 取候选并集（Union Deduplication）一次编译** |
| **M 维动态剪枝** | C++ 内硬编码简单块大小过滤 | Python 侧 **`MotherHeuristic` 按 Family 独立追踪 `mb_range` 与零接受黑名单** |
| **历史分数更新** | 取历史极小值 `min(old, new)`（极易被单次高频毛刺永久污染） | **多轮实测中位数覆盖更新**（每次每次只做 Top 5% 慢样本截尾均值 + 多轮中位数） |
| **大 M 热稳态防护** | 无（低功耗慢核与高功耗快核交替测，导致温控失真误选） | **决赛剔除慢 `>2×` 的 `warp_mma` + `(cluster_m, is_raster)` 多样性保送 + 700W 热稳态预热** |

---

### 3.2 六大 Kernel Family 独立分池架构（Per-Family Pool, `RETAIN = 30`）

V18 将所有候选配置按底层硬件机制严格划分为 **6 个互不干扰的 Family**，每个 `(M, N, K)` 在每个 Family 内独立维护最多 `RETAIN = 30` 个最优父代：

1. **`smallm_transpose`**（mode `20000000+`）：`64×{8,16}×{128,256}`, `Stages=3..6` 转置 WGMMA，专攻 `M ≤ 128`（统治 `M = 1..16`）；
2. **`wgmma`**（非 Persistent，mode `< 10000`）：`{64,128}×{64,128}×{128,256}`, `Stages=3..6`, `TmaStore`, `MGroup` 单块 WGMMA，主攻 `M = 32..128`；
3. **`persistent_wgmma`**（mode `≥ 8900` 含千万级扩展编码）：384T Persistent Pingpong，搜索 `Tile={64×128, 128×128, 64×256}`、`Stages=3..9`、`ClusterM={2,4,8,16}`、`Persistent={1(默认), 2(Raster)}`、`OutputStages={1,2}`，统治 `M = 128..8192`；
4. **`warp_mma`**（mode `6400000+`）：提纯版 `m16n8k32` Warp MMA（含 `K_slice`、`K_split`、`grid_layout`、`n_swizzle`），在极少数特殊长宽比点补位；
5. **`wgmma_fixed`**：固定尺寸直连轻量基线；
6. **`wgmma_splitk`**（mode `40000000`）：受限 WGMMA Split-K2（INT32 双平面写出 + 独立规约核），针对 `M ∈ {64, 128}, N=5120, K=12800` 补充 K 维并行度。

---

### 3.3 16 步单维度渐进 Stage 调度与 TopK 演进对照

对每一组 `(N, K)`，调优器不是暴力笛卡尔积，而是按 **16 步 `STAGE_SCHEDULE`** 逐阶段只放开**某一个 Family 的某一个参数维度**，基于上一阶段的优胜父代派生子代，跨该 `(N, K)` 下所有目标 `M` 去重后仅编译一次动态库：

| 执行序号 | 所属 Family | Stage 名称（扩展维度） | V14–V15（旧全局混池） | V16–V17 TopK | **V18 TopK（最终版）** | 设计目的与关键改进 |
|---:|---|---|---:|---:|---:|---|
| 1 | `warp_mma` | `base`（基础块尺寸枚举） | 全局 60 | 30 | **30** | 保留小 M 基础块覆盖面 |
| 2 | `wgmma` | `base`（非 persistent 种子） | 全局 60 | 8 | **8** | 锁定 `64×64` / `128×128` 主力单块 |
| 3 | `wgmma_fixed` | `fixed_path` | — | 1 | **1** | 固定路径锚点 |
| 4 | `smallm_transpose` | `exhaustive`（窄 Tile 全枚举） | 全局混跑 | 20 | **20** | 候选总数少，一次全量测透确保 `M≤16` 100% 胜率 |
| 5–8 | `warp_mma` | `k_slice` → `k_split` → `grid_layout` → `n_swizzle` | 30 / 30 / 10 / 10 | 20 / 20 / 8 / 8 | **20 / 20 / 8 / 8** | 逐级确定 Warp 路线切片、Split-K 与网格排布 |
| 9–12 | `wgmma` | `tile_k` → `pipeline_depth` → `tma_store` → `m_group` | 30 / 30 / 10 / 10 | 8 / 8 / 8 / 6 | **8 / 8 / 8 / 6** | 逐级收敛非 persistent 的 `TileK=256`、`Stages` 与 `TmaStore` |
| 13 | `persistent_wgmma` | `seed`（Tile × Stages × Raster 种子） | 全局混跑 | 6 | **6** | 注入 `64×128 P6..9`、`128×128 P4..6`、`64×256 P4..5` |
| 14 | `persistent_wgmma` | `cluster_m`（扩展 Cluster 2/4/8/16） | 全局 10 | 4 | **`6`（↑）** | **V18 放宽 50%**：防止多 Cluster 变体在噪声下过早出局 |
| 15 | `persistent_wgmma` | `scale_output`（扩展 `OutputStages=1/2`） | 全局 10 | 4 | **`6`（↑）+ 去重** | **V18 消除 `SCALE_REGS=ON` 下等价的 `a_scale_policy=0/1/2` 三倍冗余**，名额全留给有效配置 |
| 16 | `wgmma_splitk` | `split_k2` | — | 1 | **1** | 特定长 K 点竞争入池 |

---

### 3.4 `MotherHeuristic` 跨 M 递增窗口剪枝（`bench_full_ab.py`）

同一 `(N, K)` 下有 24 个从小到大排列的 `M`（`1..8192`）。如果每个 `M` 都把编译进 `.so` 的上百个候选全跑一遍，耗时将难以承受。`bench_full_ab.py` 中的 `MotherHeuristic` 按升序遍历 `M`，为**每个 Family 独立维护状态机**动态剪枝：

1. **自适应 `mb`（M-Block 尺寸）滑动窗口 `[minimum, maximum]`**：
   - 随着 `M` 增大，窗口上界 `maximum` 自动推进到第一个 `≥ 1.5 * M` 的合法 `TileM`；
   - 当前 `M` 测完后，将该 Family 最快候选的 `mb` 设为下一个更大 `M` 的新下界 `minimum`（因为更大的 `M` 几乎不可能反而退回更碎的 `TileM`），同时把本轮进入 `topk` 且延迟不超过最快者 `4× / 2× / 1.5×`（分别对应 `M ≤ 512 / ≤ 1024 / > 1024`）的优胜 `mode` 加入 `previous` 白名单跨 M 保送。
2. **零接受淘汰黑名单（Never-Accepted Blacklist）**：
   - 若某候选已被测试多次却**从未进入过任何 `M` 的合格前列（`accepts == 0`）**，一旦其 `mb < maximum` 或在 `mb == maximum` 处连续陪跑超过阈值（`4 / 8 / 12 / 16` 次），后续更大的 `M` 直接跳过测量。

---

### 3.5 抗噪更新、决赛多样性保送与大 M 700W 热稳态机制

H100 在大矩阵连续满载下极易触及 **700W TDP 功耗墙**，SM 频率可在几百毫秒内从 `1980 MHz` 掉到 `1635 MHz`（单核耗时波动高达 `15%~20%`）。V18 通过四道防线彻底解决了搜索与决赛阶段的温控误选：

1. **清 L2 + 截尾均值 + 多轮中位数 `retain()`**：
   - 每次计时前在 CUDA start event 之外清零 **256 MiB 显存缓冲**刷空 50 MB L2 Cache，杜绝热缓存作弊；
   - 单轮跑 20 次迭代，剔除最慢 5%（1 次离群毛刺）对前 19 次取均值；搜索阶段跑 3 轮取**中位数**，决赛与 CUTLASS 对照跑 **10 轮交错取中位数**；
   - `retain()` 中若已保留的老候选在新阶段再次被测，**直接用新测中位数覆盖旧分数**（`kept[c] = latency`），并辅以保底桶检查，确保每种 `(cluster_m, is_raster)` 至少留种进入池中。
2. **决赛慢核剔除（防止低功耗核“偷冷 GPU”）**：
   - 早期大 M（如 `8192×24576×4096`）决赛把 1.3 ms 的 `persistent_wgmma` 和 3.5 ms 的 `warp_mma` 交错混测：每次跑完 20 次低功耗 `warp_mma`（耗时 70 ms），GPU 就会显著降温，紧随其后的高功耗 `Cluster4` / `64×256` 趁冷跑出虚高 boost 频率夺冠，结果到同轮单挑 CUTLASS 持续 700W 满载时严重降频败北。
   - V18 `select_final_candidates()` 明确规定：**若 `warp_mma` 最快候选已比全局最优慢 `> 2.0×`，直接将其剔除出 `final` 决赛名单**，保证决赛全程处于一致的高负载热包络内。
3. **决赛 `(cluster_m, is_raster)` 多样性保送**：
   - `select_final_candidates()` 对 `persistent_wgmma` 先剔除 `a_scale_policy` 等价重复项，再按 `(cluster_m, is_raster, cluster2 时区分 Stages=5/6)` 分桶，**优先保送每个桶的第一名进入决赛**（上限 8 项，余下名额按总排名补齐），确保 `Cluster2`（低功耗稳态强）与 `Cluster4/8/16`（高带宽上限强）在 10 轮决赛中正面对决。
4. **大 M 热稳态预热（Thermal Steady-State Warmup）**：
   - 在 `bench_full_ab.py` 正式进入 `round 0` 计时前，对 `M ≥ 4096` 额外执行 1 轮完整 `benchmark()` 预热，对 **`M ≥ 8192` 强化为连续 3 轮完整预热**，使第一轮计时起 GPU 即处于与生产持续推理一致的热稳态。

---

## 四、最终优化成效总览（V18 vs vLLM CUTLASS）

经过上述从母版单一路线到 V18 异构多路线 + 结构化调优的完整演进，统一编译生成的 V18 全量 288-shape 动态库（`libmygemm_latest.so`，共实例化 36 个最优模板服务全部 288 个 shape）在同进程、同输入、10 轮 × 20 次同轮交错基准下的最终成绩如下：

- **288 个 Winner 的路线分布**：
  - `smallm_wgmma_transpose`：**187 项**（统治 `M = 1..16` 权重带宽受限区）
  - `wgmma`（含非 Persistent `64×64×256` / `128×128` 与 Persistent Pingpong `Cluster 2/4/8/16`）：**94 项**（统治 `M = 32..8192` 全计算与混合区）
  - `warp_mma`（提纯版 `m16n8k32`）：**7 项**（极小 M 特定长宽比补位）

| M 档位 | Shape 数 | V18 胜出数（`> 1.00×`） | 胜率 | 几何平均加速比（vs CUTLASS） | 最低加速比 | 最高加速比 | 主导 Kernel 形态 |
|---|---:|---:|---:|---:|---:|---:|---|
| `1..16` | 192 | **192** | **100.0%** | **1.0664×** | 1.0287× | 1.1394× | 转置 WGMMA `64×8/16×256` P5–P6 |
| `32` | 12 | **11** | **91.7%** | **1.0138×** | 0.9925× | 1.0419× | 非 Persistent `64×64×256` P5–P6（预取+半Epilogue） |
| `64` | 12 | **12** | **100.0%** | **1.0167×** | **1.0025×** | 1.0441× | 非 Persistent `64×64×256` P5–P6 |
| `128` | 12 | **11** | **91.7%** | **1.0401×** | 0.9980× | 1.1552× | Persistent Pingpong `64×128×128` **P8–P9** / 非 Persistent `128×128` |
| `1024` | 12 | 9 | 75.0% | **1.0458×** | 0.9890× | 1.1000× | Persistent Pingpong `128×128×128` P5–P6 Cluster2/4 |
| `2048` | 12 | 8 | 66.7% | **1.0268×** | 0.9888× | 1.0987× | Persistent Pingpong `128×128×128` P5–P6 Cluster2/4 + 混合 Raster |
| `3072` | 12 | **12** | **100.0%** | **1.1085×** | **1.0219×** | **1.1996×** | Persistent Pingpong `128×128×128` P6 Cluster2/4/8 + 混合 Raster |
| `4096` | 12 | **11** | **91.7%** | **1.0601×** | **0.9938×** | 1.1142× | Persistent Pingpong `128×128×128` P5–P6 Cluster2/4/8 |
| `8192` | 12 | **10** | **83.3%** | **1.0210×** | 0.9752× | 1.0909× | Persistent Pingpong Cluster2/4/8 + 守卫式 2D L2 Swizzle |
| **全量合计** | **288** | **276** | **95.8%** | **1.0579×** | **0.9752×** | **1.1996×** | **全部 9 个 M 档位几何平均 `> 1.00×`** |
