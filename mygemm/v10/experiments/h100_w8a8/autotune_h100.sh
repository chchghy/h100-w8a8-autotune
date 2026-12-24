#!/usr/bin/env bash
# Build and time all supported native candidates for the standard 288 shapes.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(cd -- "$here/../.." && pwd)
build_dir=${MYGEMM_TUNE_BUILD_DIR:-"$project/build/full-shape-autotune"}
results_dir=${MYGEMM_TUNE_RESULTS_DIR:-"$build_dir/results"}
nvcc=$(command -v -- "${NVCC:-nvcc}")
: "${MYGEMM_CUTLASS_ROOT:?Set MYGEMM_CUTLASS_ROOT to the CUTLASS source directory}"

mkdir -p "$build_dir" "$results_dir"
build_dir=$(cd -- "$build_dir" && pwd)
ms=( {1..16} 32 64 128 1024 2048 3072 4096 8192 )
python3 "$here/prepare_codegen.py" --mygemm-dir "$project/mygemm" \
  --best-data "$project/mygemm"/scripts/best_gemm_data/best_gemm.data.* \
  --output-dir "$build_dir" --m "${ms[@]}"
cmake -S "$here" -B "$build_dir/cmake" -DCMAKE_CUDA_COMPILER="$nvcc" \
  -DMYGEMM_DIR="$project/mygemm" -DMYGEMM_CODE_GEN_DIR="$build_dir/code_gen" \
  -DMYGEMM_NATIVE_SM90=pingpong_scale -DMYGEMM_HOPPER_M_TILE= \
  -DMYGEMM_CUTLASS_ROOT="$MYGEMM_CUTLASS_ROOT"
cmake --build "$build_dir/cmake" --target mygemm_fixed_best -j "${AUTOTUNE_JOBS:-8}"

python3 -u "$here/bench_full_ab.py" --library "$build_dir/cmake/libmygemm_fixed_best.so" \
  --rounds 10 --iterations 20 --output "$results_dir/candidates.csv" \
  --tune-output "$results_dir/best_config.csv" "$@"
