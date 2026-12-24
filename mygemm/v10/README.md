# V10：Persistent 主循环与调度参数化

基于 V9 的双 kernel family 调优，集中整理 persistent WGMMA 的调度与主循环配置：

- persistent schedule：顺序、raster、half-grid、three-quarter-grid。
- Pipeline depth：P3/P4/P5/P6。
- Persistent tile：64×128×128 和 128×128×128。
- consumer 从 pipeline 状态取得 stage，并做 warp 内广播。

源码恢复为本次 kernel 合并前的历史 V25 基底。它不包含 V11 的 A-scale 策略或可调输出缓冲深度；调优为 Base + Stage 1–4 + final。历史五个 shape 的 V25 性能数据对应此基底，不等于全量最佳性能。

入口：`bash autotune.sh`；结果目录须为新目录。V9 的 Warp MMA 与非 persistent WGMMA 路径继续保留。
