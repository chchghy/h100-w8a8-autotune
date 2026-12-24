# V19: persistent Pingpong `TileN=256` 候选

V19 从 V18 的隔离副本继续实现 persistent WGMMA Pingpong 的 256 列输出 tile。V14、V16、V18 的源代码和结果保留不动。旧的 `TileN=128` 默认路径与 mode 编号保持原样。

新候选只在 Stage 4 加入：`TileM=64, TileN=256, TileK=128, Stages=4/5, TMA store=1`，并搜索 persistent 调度 `1..4` 与 cluster `2/4/8`。shape 过滤仅让 `M>=1024, N>=5120` 且满足 tile 对齐的形状进入候选；构建时还会通过 CUDA kernel resource 检查筛除 shared memory、寄存器或 occupancy 不合格的实例。Stage 5 继续沿用既有 A scale / output-stage 参数扩展。

TileN 已贯穿 pingpong 的 B shared layout 和存储、TMA descriptor/加载、任务坐标、WGMMA C fragment、B scale 缓存以及分段 epilogue/TMA 输出。单 tile 路径仍使用原有 `TmaSharedStorage`，不接受 256 列候选。

这是待 H100 正确性与配对性能验证的搜索候选，目前没有性能结论。相关实现位于 `experiments/h100_w8a8/native_sm90_pingpong_device.cuh`、`native_sm90_int8.cu` 和 `latest_tuning.py`；模式及 shape 过滤由 `test_latest_tuning.py` 覆盖。
