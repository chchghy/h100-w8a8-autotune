#!/usr/bin/env bash
set -euo pipefail
root=/home/gehongyu/mygemm_h100_ab
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export NVCC="${NVCC:-$root/tools/cuda/bin/nvcc}"
export LD_LIBRARY_PATH="$root/tools/cuda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to an available H100}"
for v in {1..7}; do
    echo "[build] v$v"
    bash "$root/mygemm/v$v/build.sh"
done
out="${VERSION_BENCH_OUTPUT:-$root/results/version-comparison-$(date +%Y%m%d-%H%M%S)}"
python3 -u "$here/bench_versions.py" --output-dir "$out" "$@"
