# V9：Warp MMA 与 WGMMA 调优

每组 N/K 独立完成 Base、Stage 1–4 和 Final，再进入下一组；默认 12 组 N/K、24 个 M。每个 N/K 内对每 M 保留的配置执行 sort -u 汇集后扩展；两类 kernel 各自保留。Warp MMA 使用 0827 的 M block 范围及在线测试/接受次数启发式；WGMMA 保留相同动态范围和计数机制，但不用 Warp 的固定 M block 范围，因为 WGMMA 没有 8 行 tile。每个 M 的候选共享最大 workspace，候选串行执行并同步。启发式可能排除某些配置，不能保证全局最优。

设置 NVCC、MYGEMM_CUTLASS_ROOT 和 CUDA_VISIBLE_DEVICES，设置一个不存在的 MYGEMM_TUNE_RESULTS_DIR，再执行 `AUTOTUNE_JOBS=8 bash autotune.sh`。日志 `[heuristic]` 显示每个 M / family 的可用和筛选数；`[autotune] N=... K=... complete` 标记一组结束。调优会新建结果目录，拒绝覆盖已有目录。

结果目录的 `candidates.csv` 为汇总数据，`n<N>.k<K>/best_config.csv` 是对应 N/K 的赢家，`n<N>.k<K>/stages/cmake/libmygemm_latest.so` 是该组最终候选的库；全部 N/K 结束后将赢家生成到统一库 `final_codegen/cmake/libmygemm_latest.so`，根目录 `best_config.csv` 记录统一库的相对路径；每组目录中的库仅供阶段诊断，不应在同一进程同时加载。每组 `stages/*.parents.txt` 记录经 sort -u 后的父配置；与其对应的库一起使用 mode。
