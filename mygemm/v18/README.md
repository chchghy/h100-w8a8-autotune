# MyGEMM H100 V21：按路线分阶段调优

V21 的目标是让每轮日志能直接回答两件事：**当前测哪条 kernel 路线？这轮只改变了哪个参数？** 这里的阶段是调优顺序，不会把所有参数做一次性笛卡尔积。

## 一句话理解

可以把 autotune 看成几条不同底盘的赛车分别调校：Warp MMA 和 WGMMA 是不同底盘；每条路线先选输出 tile，再调 K 并行或流水参数，最后比较各路线在每个 M 上的最终成绩。一个 M 的好配置不会因为另一个 M 的成绩更好而被覆盖。

## 调优路线

| 路线 | 轮次 | 每轮主要改变什么 | TopK |
|---|---|---|---:|
| Warp MMA | Base | `M/N block` 与 `M/N warp` tile | 30 |
|  | K-slice | `K slice count/size` | 20 |
|  | K-split | `K split count` | 20 |
|  | Grid layout | 二维 CTA 网格映射 | 8 |
|  | N swizzle | N block 的 swizzle mask | 8 |
| 普通 WGMMA | Base tile | `TileM/TileN` | 8（合法候选不足时全部保留） |
|  | TileK | 每轮 WGMMA K 深度 | 8 |
|  | Pipeline depth | shared-memory 流水级数 | 8 |
|  | TMA store | 普通写回或 TMA 写回 | 8 |
|  | MGroup | 只对已有宽 `128×128` TMA-store 路线测 grouped raster | 6 |
| Persistent WGMMA | Seed | 从 `TileN=128` 的 TMA-store WGMMA 父配置生成 persistent 候选；另保留已有 `64×256` 大 M 宽 tile 种子 | 6 |
|  | ClusterM | 对种子单独比较 `2/4/8/16` 个 CTA 的 M cluster | 4 |
|  | Scale/output | `AScalePolicy × OutputStages` | 4 |
| 小 M 转置 WGMMA | Exhaustive | 一次性比较已有 20 个小 M 候选；不在后续空轮次重复测 | 20 |
| WGMMA SplitK | SplitK2 | 只测已实现的 `(64,5120,12800)` 与 `(128,5120,12800)` 专用路径 | 1 |
| 固定统一路径 | Fixed path | 将现有 M=128 固定路径作为一次性候选比较 | 1 |

`consumer_groups` 是编译期的全局设置，默认 `2`；它不是每个候选独立变化的参数。需要比较 1 个 consumer warpgroup 时，应单独用 `--consumer-groups 1` 再跑一轮调优。已测变慢的 ClusterN=8 M=32 特例不进入主搜索。

## TopK 和跨 M 汇集

每个 shape、每条路线在当前 stage 按该配置多次测量的**中位延迟**筛选 TopK；M 的慢配置阈值也比较本轮中位数。已在历史池中的配置若本轮再次测量，就用本轮中位数替换旧分数，即使它没进本轮 TopK 也会更新，避免历史上的一次偶然低延迟一直影响排序；本轮未重测的旧配置保留最近一次中位数。从未进入历史池的新配置，只有进入本轮 TopK 才能加入。随后按保存的中位数排序，并按每个 M、每条路线最多保留 30 个配置。生成下一轮候选时，脚本把相同 N/K 下各 M 保留的**同一路线**父配置取并集、去重，再按当前 M 的合法性过滤并扩展下一类参数。不同 kernel 路线互不挤占名额。缩小 TopK 不减少 Base 轮本身的候选编译和测速量，主要减少后续 stage 扩展的父配置数。

最后每个 M 从每条路线各取最多 3 个候选，汇总后进行多轮复测；winner 只按这次 final batch 的中位延迟选择。SplitK2 通过单独 mode 接入同一 bridge；其 workspace 会按 `2 × M × N × sizeof(int32)` 传给 benchmark，正确性由 `bench_full_ab.py` 对完整调用结果检查。

## 代码入口

- `experiments/h100_w8a8/latest_tuning.py`：family-stage 顺序、候选展开、TopK 合并、最终挑选。
- `experiments/h100_w8a8/latest_bridge.cpp`：Warp MMA、WGMMA、固定路径及 SplitK2 mode 的统一测试入口。
- `experiments/h100_w8a8/native_sm90_int8.cu`：H100 TMA/WGMMA kernel；SplitK2 复用已有 `mygemm_wgmma_splitk2_run`。
- `experiments/h100_w8a8/bench_full_ab.py`：按候选计划编译后的库执行 benchmark 和结果校验。
- `experiments/h100_w8a8/test_latest_tuning.py`：stage 顺序、family 池隔离、跨 M 去重汇集及 SplitK2 shape 边界测试。

## H100 上运行

```bash
cd /home/gehongyu/mygemm_h100_ab/mygemm/v21-structured-autotune
export CUDA_VISIBLE_DEVICES=0
export NVCC=/home/gehongyu/mygemm_h100_ab/tools/cuda/bin/nvcc
export MYGEMM_CUTLASS_ROOT=/home/gehongyu/mygemm_h100_ab/tools/cutlass-4.4.2
export MYGEMM_TUNE_RESULTS_DIR="$PWD/results/v21-$(date +%Y%m%d-%H%M%S)"

# 对指定 shape 调优时，每个 shape 重复传入 --shape M N K。
AUTOTUNE_JOBS=8 bash experiments/h100_w8a8/autotune_latest.sh \
  --shape 128 5120 6400 --shape 8192 24576 4096
```

默认不传 `--shape` 时按当前 `bench_cutlass_int8.py` 定义的默认 shape 集合调优。结果目录包含按 N/K 划分的 `stages/`、逐候选 `candidates.csv`、每个 N/K 的 `best_config.csv`、最终统一库及其 `verification.csv`。脚本创建新结果目录，拒绝覆盖已有目录。

## 本地轻量检查

```bash
python3 -m py_compile experiments/h100_w8a8/latest_tuning.py \
  experiments/h100_w8a8/bench_full_ab.py \
  experiments/h100_w8a8/test_latest_tuning.py
python3 -m unittest discover -s experiments/h100_w8a8 -p 'test_*.py'
```

性能结论必须以 H100 实测为准；这里的文档只描述搜索流程，不预填结果。
