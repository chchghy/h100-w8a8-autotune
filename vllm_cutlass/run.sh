#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=GPU-21571d08-1f45-394e-4e0f-354e86887009
export PYTHONPATH="$PWD/.vllm-wheel${PYTHONPATH:+:$PYTHONPATH}"
trap 'status=$?; printf "RUN_EXIT=%s\n" "$status"' EXIT
date -Is
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.used,utilization.gpu --format=csv
python3 -u bench.py --smoke --mygemm-data best_gemm_data --output cutlass_int8_smoke.csv
echo 'Smoke passed. Starting full benchmark.'
python3 -u bench.py --mygemm-data best_gemm_data --output cutlass_int8_all.csv
