#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$HERE/../.." && pwd)
MYGEMM_DIR="$PROJECT_ROOT/mygemm"
BEST_DATA="$MYGEMM_DIR/scripts/best_gemm_data/best_gemm.data.n4096.k4096"
BUILD_DIR="${MYGEMM_BASELINE_BUILD_DIR:-$HERE/build}"
NVCC="${NVCC:-nvcc}"
JOBS="${JOBS:-8}"
MS=(1 8 64 128 1024 8192)
LINEINFO="${MYGEMM_LINEINFO:-0}"
HOPPER_M_TILE="${MYGEMM_HOPPER_M_TILE:-}"
NATIVE_SM90="${MYGEMM_NATIVE_SM90:-}"
CUTLASS_ROOT="${MYGEMM_CUTLASS_ROOT:-}"

if [[ ! -x "$NVCC" ]] && ! command -v "$NVCC" >/dev/null 2>&1; then
  printf 'nvcc not found: %s (set NVCC to the CUDA 13.3 nvcc path)\n' "$NVCC" >&2
  exit 2
fi
NVCC=$(command -v "$NVCC")
if [[ ! -f "$BEST_DATA" ]]; then
  printf 'best_gemm_data not found: %s\n' "$BEST_DATA" >&2
  exit 2
fi

mkdir -p "$BUILD_DIR"
BUILD_DIR=$(cd -- "$BUILD_DIR" && pwd)
CODEGEN_ARGS=(--mygemm-dir "$MYGEMM_DIR" --best-data "$BEST_DATA" --output-dir "$BUILD_DIR" --m "${MS[@]}")
python3 "$HERE/prepare_codegen.py" "${CODEGEN_ARGS[@]}"

# Optional private source staging lets later kernel variants replace only .cuh.
CUH_OVERRIDE="${MYGEMM_CUH_OVERRIDE:-}"
if [[ -z "$CUH_OVERRIDE" ]]; then
  case "$NATIVE_SM90" in
    adaptive|tuned|persistent|pingpong*) CUH_OVERRIDE="$HERE/variants/v7_launch_bounds.cuh" ;;
  esac
fi
if [[ -n "$CUH_OVERRIDE" ]]; then
  if [[ ! -f "$CUH_OVERRIDE" ]]; then
    printf 'MYGEMM_CUH_OVERRIDE not found: %s\n' "$CUH_OVERRIDE" >&2
    exit 2
  fi
  MYGEMM_DIR="$BUILD_DIR/mygemm_source"
  mkdir -p "$MYGEMM_DIR"
  for file in CMakeLists.txt int8_gemm.cu int8_gemm.h int8_gemm.cuh; do
    cp "$PROJECT_ROOT/mygemm/$file" "$MYGEMM_DIR/$file"
  done
  cp "$CUH_OVERRIDE" "$MYGEMM_DIR/int8_gemm.cuh"
fi

if [[ -n "$HOPPER_M_TILE" ]]; then
  if [[ "$HOPPER_M_TILE" != 64 && "$HOPPER_M_TILE" != 128 && "$HOPPER_M_TILE" != auto ]]; then
    printf 'Set MYGEMM_HOPPER_M_TILE to 64, 128, or auto when enabling the Hopper CUTLASS path\n' >&2
    exit 2
  fi
fi

cmake -S "$HERE" -B "$BUILD_DIR/cmake" \
  -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DMYGEMM_DIR="$MYGEMM_DIR" \
  -DMYGEMM_CODE_GEN_DIR="$BUILD_DIR/code_gen" \
  -DMYGEMM_LINEINFO="$([[ "$LINEINFO" == 1 ]] && printf ON || printf OFF)" \
  -DMYGEMM_HOPPER_M_TILE="$HOPPER_M_TILE" \
  -DMYGEMM_NATIVE_SM90="$NATIVE_SM90" \
  -DMYGEMM_CUTLASS_ROOT="$CUTLASS_ROOT"
cmake --build "$BUILD_DIR/cmake" --target mygemm_fixed_best -j "$JOBS"
printf '\nBuilt: %s\n' "$BUILD_DIR/cmake/libmygemm_fixed_best.so"
