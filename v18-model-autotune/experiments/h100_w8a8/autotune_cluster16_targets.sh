#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
results_root=${MYGEMM_TUNE_RESULTS_ROOT:-"$here/results"}
run_id=$(date -u +%Y%m%d-%H%M%S)-$$
export MYGEMM_TUNE_RESULTS_DIR="$results_root/cluster16-targets-$run_id"

echo "[cluster16 autotune] results=$MYGEMM_TUNE_RESULTS_DIR"
exec python3 -u "$here/latest_tuning.py" \
  --shape 2048 5120 2048 \
  --shape 4096 4096 12288 \
  --shape 8192 24576 4096 \
  --shape 8192 25600 5120 \
  --rounds 10 --search-rounds 3 --iterations 20
