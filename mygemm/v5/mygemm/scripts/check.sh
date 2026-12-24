#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
exe="../../build/mygemm/test_my_gemm"
map_file="../code_gen/init_best_gemm.cpp"
if [[ ! -x "$exe" ]]; then
    echo "Missing test executable at $exe. Build test_my_gemm from the project root first." >&2
    exit 1
fi
if [[ ! -f "$map_file" ]]; then
    echo "Missing generated best-GEMM map at $map_file" >&2
    exit 1
fi

mapfile -t nk_list < <(python3 - "$map_file" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8")
for n, k in sorted(set((int(n), int(k)) for n, k in re.findall(
    r"BestGemmConfig\s*\{\s*(\d+)\s*,\s*(\d+)\s*\}", text
))):
    print(n, k)
PY
)
if [[ ${#nk_list[@]} -eq 0 ]]; then
    echo "No BestGemmConfig entries found in $map_file" >&2
    exit 1
fi

echo "[INFO] Extracted ${#nk_list[@]} tuned (N,K) shapes from init_best_gemm.cpp"
for nk in "${nk_list[@]}"; do
    read -r n k <<< "$nk"
    echo "[INFO] Testing fallback and best GEMM for N=$n K=$k"
    "$exe" 6 "$n" "$k" 0
done
echo "[INFO] Best/fallback benchmark completed for all registered shapes"
