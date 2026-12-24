#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$project"
v14_pid=870650
v14_results=/home/gehongyu/mygemm_h100_ab/mygemm/v14-cluster4/results/v14-full-20261209-123325
v14_log="${v14_results}.log"

echo "[queue] waiting for V14 PID ${v14_pid} to finish"
waited=0
while kill -0 "$v14_pid" 2>/dev/null; do
    sleep 60
    waited=$((waited + 60))
    if (( waited % 600 == 0 )); then
        echo "[queue] still waiting for V14; elapsed=${waited}s"
    fi
done

grep -Fq '[latest autotune] completed 288 shapes' "$v14_log"
python3 - "$v14_results/best_config.csv" "$v14_results/final_codegen/winners.json" <<'PY'
import csv
import json
import sys

with open(sys.argv[1], newline="") as f:
    rows = list(csv.DictReader(f))
shapes = {(int(row["M"]), int(row["N"]), int(row["K"])) for row in rows}
with open(sys.argv[2]) as f:
    winners = json.load(f)
if len(rows) != 288 or len(shapes) != 288 or len(winners) != 288:
    raise SystemExit(f"V14 artifacts incomplete: rows={len(rows)}, unique={len(shapes)}, plans={len(winners)}")
PY

echo "[queue] V14 tuning complete; waiting for H100 to become idle before CUTLASS comparison"
waited=0
while :; do
    gpu_state=$(nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -n 1)
    gpu_util=${gpu_state%%,*}
    gpu_mem=${gpu_state#*,}
    gpu_util=${gpu_util//[[:space:]]/}
    gpu_mem=${gpu_mem//[[:space:]]/}
    if (( gpu_util <= 10 && gpu_mem <= 4096 )); then
        break
    fi
    sleep 120
    waited=$((waited + 120))
    if (( waited % 600 == 0 )); then
        echo "[queue] H100 still occupied (util=${gpu_util}%, memory=${gpu_mem} MiB); waited=${waited}s"
    fi
done

export PATH="/home/gehongyu/mygemm_h100_ab/tools/cuda/bin:$PATH"
export MYGEMM_CUTLASS_ROOT="/home/gehongyu/mygemm_h100_ab/tools/cutlass-4.4.2"
vllm_op=/home/gehongyu/mygemm_h100_ab/cutlass_w8a8/.vllm-wheel/vllm/_C_stable_libtorch.abi3.so
export PYTHONPATH="/home/gehongyu/mygemm_h100_ab/cutlass_w8a8/.vllm-wheel${PYTHONPATH:+:$PYTHONPATH}"
test -f "$MYGEMM_CUTLASS_ROOT/include/cute/tensor.hpp"
test -f "$vllm_op"

results="$project/results/v14-vllm-cutlass-all288-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$results"
library="$v14_results/final_codegen/cmake/libmygemm_latest.so"
plan="$v14_results/final_codegen/winners.json"
test -s "$library"
test -s "$plan"
python3 "$project/experiments/h100_w8a8/bench_full_ab.py" \
    --library "$library" --candidate-plan "$plan" --vllm-op "$vllm_op" \
    --output "$results/raw.csv" --rounds 5 --iterations 20

python3 - "$results/raw.csv" "$results/summary.csv" <<'PY'
import csv
import math
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, ".")
from bench_cutlass_int8 import MS, NKS

samples = defaultdict(lambda: defaultdict(list))
configs = {}
with open(sys.argv[1], newline="") as f:
    for row in csv.DictReader(f):
        shape = (int(row["M"]), int(row["N"]), int(row["K"]))
        backend = "cutlass" if row["backend"] == "vllm" else "v14"
        samples[shape][backend].append(float(row["us"]))
        if backend == "v14":
            configs[shape] = row["config"]

expected = {(m, n, k) for n, k in NKS for m in MS}
if set(samples) != expected:
    raise SystemExit(f"shape coverage mismatch: got={len(samples)}, expected={len(expected)}")

rows = []
for shape, values in sorted(samples.items()):
    if set(values) != {"v14", "cutlass"}:
        raise SystemExit(f"missing V14/CUTLASS samples for {shape}")
    v14 = statistics.median(values["v14"])
    cutlass = statistics.median(values["cutlass"])
    rows.append((*shape, configs[shape], f"{v14:.6f}", f"{cutlass:.6f}", f"{cutlass/v14:.6f}"))

with open(sys.argv[2], "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("M", "N", "K", "config", "v14_us", "cutlass_us", "v14_over_cutlass"))
    writer.writerows(rows)

ratios = [float(row[-1]) for row in rows]
print(f"[compare] shapes={len(rows)} geomean={math.exp(sum(math.log(x) for x in ratios)/len(ratios)):.4f}x "
      f"share_over_cutlass={sum(x > 1 for x in ratios)/len(ratios):.1%} "
      f"share_at_least_1.2x={sum(x >= 1.2 for x in ratios)/len(ratios):.1%} "
      f"min={min(ratios):.4f}x max={max(ratios):.4f}x")
for label, keep in (("M1-16", lambda m: m <= 16), ("M32-128", lambda m: 32 <= m <= 128),
                    ("M1024+", lambda m: m >= 1024)):
    values = [float(row[-1]) for row in rows if keep(int(row[0]))]
    print(f"[compare] {label} shapes={len(values)} geomean="
          f"{math.exp(sum(math.log(x) for x in values)/len(values)):.4f}x "
          f"share_at_least_1.2x={sum(x >= 1.2 for x in values)/len(values):.1%}")
PY

echo "[queue] V14 full CUTLASS comparison complete: $results"
