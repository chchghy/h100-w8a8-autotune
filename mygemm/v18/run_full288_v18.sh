#!/usr/bin/env bash
set -euo pipefail
export PATH=/home/gehongyu/mygemm_h100_ab/tools/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
export MYGEMM_NVCC=/home/gehongyu/mygemm_h100_ab/tools/cuda/bin/nvcc
export MYGEMM_CUTLASS_ROOT=/home/gehongyu/mygemm_h100_ab/tools/cutlass-4.4.2
export MYGEMM_TUNE_RESULTS_DIR=/home/gehongyu/mygemm_h100_ab/mygemm/v18/results/v18-full288-20261214-174309
cd /home/gehongyu/mygemm_h100_ab/mygemm/v18

while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  if [ "$FREE" -ge 40000 ] && [ "$UTIL" -lt 15 ]; then
    echo "[$(date)] GPU 0 is free (${FREE} MiB free, ${UTIL}% util), starting V18 tuning..."
    break
  fi
  echo "[$(date)] Waiting for GPU 0 (${FREE} MiB free, ${UTIL}% util)..."
  sleep 30
done

SHAPE_ARGS=$(/flagos/bin/python3 - << 'PY'
import sys
sys.path.insert(0, '/home/gehongyu/mygemm_h100_ab/mygemm/v18')
from bench_cutlass_int8 import MS, NKS
args = []
for n, k in NKS:
    for m in MS:
        if m >= 32 and (m, n, k) != (8192, 24576, 4096):
            args.append(f'--shape {m} {n} {k}')
print(' '.join(args))
PY
)

/flagos/bin/python3 -u experiments/h100_w8a8/latest_tuning.py $SHAPE_ARGS --rounds 10 --search-rounds 3 --iterations 20
/flagos/bin/python3 -u build_unified_288.py /home/gehongyu/mygemm_h100_ab/mygemm/v18/results/v18-full288-20261214-174309
/flagos/bin/python3 -u experiments/h100_w8a8/bench_full_ab.py   --library /home/gehongyu/mygemm_h100_ab/mygemm/v18/results/v18-full288-20261214-174309/final_codegen_288/cmake/libmygemm_latest.so   --candidate-plan /home/gehongyu/mygemm_h100_ab/mygemm/v18/results/v18-full288-20261214-174309/final_codegen_288/winners.json   --vllm-op /home/gehongyu/mygemm_h100_ab/cutlass_w8a8/.vllm-wheel/vllm/_C_stable_libtorch.abi3.so   --output /home/gehongyu/mygemm_h100_ab/mygemm/v18/results/v18-full288-20261214-174309/paired_vs_cutlass_288.csv   --rounds 10 --iterations 20

echo '=== V18_FULL288_DONE ==='
