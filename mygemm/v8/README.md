# v8 最新版

运行入口为 bash autotune.sh。

构建目标为 mygemm_latest，生成库 libmygemm_latest.so。调优只测最新版参数生成的候选，Base 和四个 stage 按 Top60 / Top30、30、10、10 保留，跨轮合并 Top60，final 仅复测最新版 Top1。

最终配置在当次结果目录的 best_config.csv，原始计时在 candidates.csv，模板、计划和保留项在 stages/。

先设置 NVCC、MYGEMM_CUTLASS_ROOT、LD_LIBRARY_PATH 和 CUDA_VISIBLE_DEVICES，再使用新的 MYGEMM_TUNE_RESULTS_DIR 执行 autotune.sh。原版、CUTLASS、cuDNN 的对比在独立基准中进行。
