#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$HERE/../.." && pwd)
PROJECT=${MYGEMM_PROJECT_ROOT:-/home/gehongyu/mygemm_h100_ab}
V12_RUN=${MYGEMM_V12_RUN_DIR:-"$PROJECT/mygemm/v12/results/full-20261203-003606"}
VLLM_OP=${MYGEMM_VLLM_OP:-"$PROJECT/cutlass_w8a8/.vllm-wheel/vllm/_C_stable_libtorch.abi3.so"}
RESULTS=${MYGEMM_V13_RESULTS_DIR:-"$PROJECT/results/v13-smallm-transpose-$(date +%Y%m%d-%H%M%S)"}
PYTHON=${PYTHON:-/flagos/bin/python3}
NVCC=${NVCC:-/home/gehongyu/mygemm_h100_ab/tools/cuda/bin/nvcc}

mkdir -p "$RESULTS"
NVCC="$NVCC" bash "$HERE/build_smallm_dp4a.sh" "$RESULTS/build"
NVCC="$NVCC" MYGEMM_PROJECT_ROOT="$PROJECT" bash "$HERE/build_smallm_wgmma.sh" "$RESULTS/build"
"$PYTHON" "$HERE/bench_smallm.py" \
  --dp4a-lib "$RESULTS/build/libmygemm_smallm_dp4a.so" \
  --transpose-lib "$RESULTS/build/libmygemm_smallm_wgmma.so" \
  --v12-lib "$V12_RUN/final_codegen/cmake/libmygemm_latest.so" \
  --v12-best "$V12_RUN/best_config.csv" \
  --vllm-op "$VLLM_OP" \
  --output "$RESULTS/transpose_search_and_paired.csv" "$@"
