# mygemm H100 版本整理对照表（v1–v18）

当前目录直接并列存放 **v1–v18** 主线版本（`latest -> v18`）；被合并或归档消融的中间历史目录及全部 `results/` 完整保留在 `archive/v13-v25-pre-reorg/`：

- **v1–v12**：原主线保持不变
- **v13**（原 `v13-smallm-gemv`）：小 M 转置 WGMMA 与 DP4A
- **v14**（原 `v16-cluster8-m128`，合并原 `v14-cluster4` / `v15-cluster4-fullb` / `v16-cluster8-m128` / `v17-cluster16`）：多级 Cluster（4/8/16）、B Multicast 与转置覆盖至 M≤128
- **v15**（原 `v19-tileN256`）：宽输出 Tile `64x256x128` Persistent Pingpong
- **v16**（原 `v21-structured-autotune`）：分路线 Stage 调优引擎、TopK 收缩、中位数 Retain、受限 Split-K2
- **v17**（原 `v23-clean-cluster-epilogue`，合并原 `v22` + `v23`）：9-stage 深流水、`warp-uniform`、`SCALE_REGS` 预取、`DIRECT_STAGE + TRYWAIT + STMATRIX`、`Cluster4` 分布式 / `Cluster8+` full-B 分流（全量 288 项实测 **264/288 = 91.7%** 胜出 vLLM CUTLASS，几何平均 **1.0501x**）
- **v18**（最新代码，原 `v25-consolidated`，融合原 `v24-2d-swizzle`）：V17 基线 + `m_tiles >= 64 && n_tiles >= 100` 守卫式 2D L2 Tile Swizzle + 修正 `ClusterM=4` 命名（24/24 单测通过）
- **消融归档**（`archive/v13-v25-pre-reorg/`）：原 `v18-unified-m128`（0.759x）、原 `v20-single-consumer`（0.954x）等
