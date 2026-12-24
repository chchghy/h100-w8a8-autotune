#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT=${MYGEMM_PROJECT_ROOT:-/home/gehongyu/mygemm_h100_ab}
OUT_DIR=${1:-"$HERE/build"}
NVCC=${NVCC:-/home/gehongyu/mygemm_h100_ab/tools/cuda/bin/nvcc}
CUTLASS_ROOT=${CUTLASS_ROOT:-"$PROJECT/tools/cutlass-4.4.2"}

if [[ ! -f "$CUTLASS_ROOT/include/cute/tensor.hpp" ]]; then
  echo "CUTLASS headers not found: $CUTLASS_ROOT" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
"$NVCC" -std=c++17 -O3 --generate-code=arch=compute_90a,code=sm_90a \
  --expt-relaxed-constexpr --expt-extended-lambda \
  -DMYGEMM_NATIVE_SM90=1 -DMYGEMM_NATIVE_TMA=1 -DMYGEMM_NATIVE_ADAPTIVE=1 \
  -DMYGEMM_NATIVE_WGMMA_WAIT_FENCE=1 \
  -I"$CUTLASS_ROOT/include" -Xcompiler=-fPIC -shared \
  "$HERE/native_sm90_int8.cu" -lcuda -o "$OUT_DIR/libmygemm_smallm_wgmma.so"
printf 'Built: %s\n' "$OUT_DIR/libmygemm_smallm_wgmma.so"
