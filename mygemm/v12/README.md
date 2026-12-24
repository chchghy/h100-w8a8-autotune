# V12：独立 consumer 调度与完整 tile epilogue

本版在 mygemm 自写的 TMA/WGMMA Persistent Pingpong 模板上优化，没有调用 CUTLASS GemmUniversal，也没有替换成 vLLM 算子。CUTLASS 作为源码参考与独立性能对照。当前验证范围是两个目标 shape 及列出的边界测试。

## 结果

H100 80GB HBM3，132 SM；独立选定配置后，9轮×60次冷缓存 CUDA event 测量，另测 CUDA Graph。每轮去掉最高5%样本后取平均，再对9轮取中位数。两边使用相同输入、相同 BF16 输出和 FP32 per-row/per-channel scale，完整输出对照 INT32 GEMM 参考（rtol=1%、atol=0.001）。

| M×N×K | mygemm µs | CUTLASS µs | 耗时差 | mygemm TOPS |
|---|---:|---:|---:|---:|
| 1024×5120×2048 | 25.710 | 25.483 | 0.89% | 835.27 |
| 2048×2560×5120 | 49.359 | 48.764 | 1.22% | 1087.68 |

Graph耗时为25.884/49.448 us，对照25.606/48.811 us。均达到本次接近CUTLASS的目标；不据此声称全部shape达到相同性能。INT8吞吐采用TOPS=2MNK/(微秒×10^6)，未使用稀疏算力口径。

## 哪项改动有效

1. **取消尾波成对任务约束。** 原producer/consumer共享成对job范围，尾波仍要求两个consumer一起工作。改为各组独立领取`round_base + wg * cluster_grid_size`，轮次步进`consumer_groups * cluster_grid_size`，无效尾组不发TMA、不消耗sequence。两个目标均有320输出tile，132 CTA时最忙CTA从4 tile减到3 tile。TMA pipeline与有序math/epilogue屏障继续沿用mygemm实现。
2. **完整M tile专用路径。** 仅M整除TileM时由host选择FullM实例，省去epilogue逐元素M检查；其余形状继续原guard。
3. **首K块剥离与scale寄存器复用。** 热循环固定累加模式；每lane缓存实际复用的A/B scale。数学顺序仍为`(float(acc)*SFA)*SFB`。单独效果有限，结合新调度和FullM后才使第一shape进一步接近对照。

没有将无稳定收益的full-B multicast、try-wait、compact寄存器、STMatrix、小epilogue等默认启用；其消融结果保留在实验结果目录。

## 对应代码与配置

- `experiments/h100_w8a8/native_sm90_pingpong_device.cuh`：独立consumer任务分配、TMA sequence、FullM guard、首K块和scale复用。
- `native_sm90_int8.cu`：fused FullM派发、grid cap、资源检查和launch。
- `native_sm90_pingpong.cu`：fixed入口对应grid cap。
- `latest_tuning.py`及构建准备脚本：参数生成和原分stage调优；V12构建启用四个已验证机制。

两个目标的选定配置都是`128×128×128, pipeline6, cluster2, pingpong_raster, ascale0, out2`（本版mode=69139）。mode只在对应源码/编译机制下解释，不复用旧版本结果冒充新测量。

## 验证与复现

原始结果：`/home/gehongyu/mygemm_h100_ab/results/target-kernel-20261201/`。

- `v12-final-validation.csv/.log`：独立9×60最终复测。
- `v12-gridstride-fullm.csv/.log`：32种配置的配对测试与完整输出检查。
- `v12-gridstride-fullm/`：构建库、plan/configs、CMake cache、`source_snapshot/`及源码SHA256。
- `build_targets.py`、`compare_targets.py`：两shape构建和配对测试。
- `gridstride-boundaries.csv`：M255/N256、M256/N256、M511/N256、M1023/N5120（K2048），以及M2047/N2560/K5120完整输出检查；短时结果不用于性能结论。

CPU检查还覆盖jobs0–300、clusters1–66、consumer组数1/2、K tile数1/2/8，验证任务覆盖和producer/consumer状态对应。

全量autotune仍从本目录`bash autotune.sh`进入，使用新结果目录，保持逐N/K完成各stage、逐M筛选、去重和跨stage合并。此轮未重跑全部N/K，不覆盖历史性能表。latest入口暂保留V11，V12可直接通过本目录使用；V26保持暂停。

针对两个目标shape重新调优（会搜索Warp MMA与WGMMA，不需要原版best）：

```bash
cd /home/gehongyu/mygemm_h100_ab/mygemm/v12
export NVCC=/home/gehongyu/mygemm_h100_ab/tools/cuda/bin/nvcc
export PATH="$(dirname "$NVCC"):$PATH"
export MYGEMM_CUTLASS_ROOT=/home/gehongyu/mygemm_h100_ab/tools/cutlass-4.4.2
export MYGEMM_TUNE_RESULTS_DIR="$PWD/results/target-retune-$(date +%Y%m%d-%H%M%S)"
AUTOTUNE_JOBS=8 bash autotune.sh \
  --shape 1024 5120 2048 --shape 2048 2560 5120
```

这是完整stage搜索入口；本次机制对照使用的是独立的32种WGMMA候选实验，不能把二者混写成已完成全量stage搜索。
