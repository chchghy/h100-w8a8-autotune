#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
results_root=${MYGEMM_TUNE_RESULTS_ROOT:-"$here/results"}
run_id=$(date -u +%Y%m%d-%H%M%S)-$$
export MYGEMM_TUNE_RESULTS_DIR="$results_root/unified-m128-targets-$run_id"

echo "[unified M128 autotune] results=$MYGEMM_TUNE_RESULTS_DIR"
exec python3 -u "$here/latest_tuning.py" \
  --shape 128 5120 4096 \
  --shape 128 5120 5120 \
  --shape 128 5120 6400 \
  --shape 128 5120 12800 \
  --shape 128 24576 4096 \
  --rounds 10 --search-rounds 3 --iterations 20
