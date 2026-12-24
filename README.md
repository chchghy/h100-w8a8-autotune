# H100 W8A8 Per-Channel GEMM（mygemm）

本项目面向 NVIDIA H100 80GB（SM 9.0a）开发并持续优化 W8A8 per-channel GEMM（`INT8 A[M,K] × INT8 B[N,K]` + FP32 per-channel `SFA/SFB` → `BF16 C[M,N]`），并与 vLLM CUTLASS（`cutlass_scaled_mm`）和 cuDNN 进行同口径对比。

- **当前最新主线**：`mygemm/v18`（`mygemm/latest -> v18`，24/24 单元测试通过）
- **已全量验证推荐统一库**：`mygemm/v17/results/v23-full288-20261213-105452/final_codegen/cmake/libmygemm_latest.so`（288-shape 同轮配对 **264/288 = 91.7%** 胜出 vLLM CUTLASS，几何平均 **1.0501×**）

## 目录结构

```text
mygemm_h100_ab/
├── mygemm/
│   ├── original -> v1
│   ├── latest -> v18
│   ├── v1/ … v18/           主线版本并列存放
│   ├── VERSION_MAP.md       版本归档与映射说明
│   └── archive/             历史微优化实验、负向消融与 paused 目录
├── vllm_cutlass/            vLLM CUTLASS 对照入口与复现参考
├── cudnn/                   cuDNN 对照入口
├── cutlass_w8a8/            已解压的 vLLM / cuDNN wheel 运行库与基准脚本
├── benchmarks/              独立进程版本对比脚本
├── results/                 汇总性能对照工作簿与图表
├── docs/                    优化演进报告与 CUTLASS 对照文档
├── tools/                   CUDA 13.3、CUTLASS 4.4.2、Nsight Compute (ncu)
└── archive/                 早期历史备份
```

## 版本演进速览（V1–V18）

| 目录 | 核心演进内容 |
|---|---|
| `mygemm/v1`–`v3` | 原版 Warp MMA → INT32 全 K 累加与直接 epilogue → 16B `cp.async` + `m16n8k32` + `ldmatrix` |
| `mygemm/v4`–`v7` | Hopper WGMMA → TMA 整块搬运 → 多级流水/TMA store → 384T Persistent Pingpong + Cluster2 |
| `mygemm/v8`–`v11` | 统一模板入口 → Warp+WGMMA 联合搜索 → Persistent 网格/P3–P6 → AScale/OutputStages 搜索 |
| `mygemm/v12` | 独立 consumer Grid-Stride 尾波调度、`FullM` 快路径、首 K 块剥离、scale 寄存器复用 |
| `mygemm/v13` | 小 M 转置 WGMMA（`Cᵀ = B × Aᵀ`，`64×8`/`64×16`）与 DP4A 探索（`M≤16` 100% 胜出） |
| `mygemm/v14` | 多级 Cluster（4/8/16）、B Multicast 与转置覆盖至 `M≤128`（288-shape 同轮 257/288） |
| `mygemm/v15` | 宽输出 tile `64×256×128` Persistent Pingpong |
| `mygemm/v16` | 分路线 Stage 调优引擎（6 family 独立父池、TopK 收缩、中位数 retain、受限 Split-K2） |
| `mygemm/v17` | 深流水（`Stages=6..9`）、`warp-uniform` 流水线、STMatrix/TryWait/ScaleRegs 预取与 Cluster4/8 分流（**264/288 = 91.7%**，1.0501×） |
| `mygemm/v18` | `M ≥ 8192 && N ≥ 12800` 守卫式 2D L2 Tile Swizzle（`G=8`）与 Cluster4 命名清理 |

## 文档入口

- [H100 W8A8 GEMM 优化演进报告](docs/H100_W8A8_GEMM优化演进报告.md)
- [优化演进与 CUTLASS 对照](docs/优化演进与CUTLASS对照.md)
- [文档目录索引](docs/README.md)
