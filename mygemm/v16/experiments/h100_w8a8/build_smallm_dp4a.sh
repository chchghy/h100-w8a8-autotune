#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT_DIR=${1:-"$HERE/build"}
NVCC=${NVCC:-nvcc}

mkdir -p "$OUT_DIR"
"$NVCC" -std=c++17 -O3 -arch=sm_90 -lineinfo -Xptxas=-v -Xcompiler=-fPIC \
  -shared "$HERE/smallm_dp4a.cu" -o "$OUT_DIR/libmygemm_smallm_dp4a.so"
printf 'Built: %s\n' "$OUT_DIR/libmygemm_smallm_dp4a.so"
