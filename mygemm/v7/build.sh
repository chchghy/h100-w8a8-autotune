#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
export NVCC="${NVCC:-$root/tools/cuda/bin/nvcc}"
export LD_LIBRARY_PATH="$root/tools/cuda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
build="$here/build"
python3 "$here/experiments/h100_w8a8/prepare_codegen.py"   --mygemm-dir "$here/mygemm"   --best-data "$here/mygemm/scripts/best_gemm_data/best_gemm.data.n4096.k4096"   --output-dir "$build" --m 1 8 16 32 64 128 1024 8192
cmake -S "$here/experiments/h100_w8a8" -B "$build/cmake"   -DCMAKE_CUDA_COMPILER="$NVCC" -DMYGEMM_DIR="$here/mygemm"   -DMYGEMM_CODE_GEN_DIR="$build/code_gen" -DMYGEMM_NATIVE_SM90=pingpong_pipeline   -DMYGEMM_CUTLASS_ROOT="$root/tools/cutlass-4.4.2" -DMYGEMM_HOPPER_M_TILE=
cmake --build "$build/cmake" --target mygemm_fixed_best -j "${AUTOTUNE_JOBS:-8}"
