#!/usr/bin/env python3
"""Benchmark vLLM's preallocated CUTLASS W8A8 INT8 operator on H100."""

import argparse
import csv
import math
import re
from pathlib import Path


MS = (*range(1, 17), 32, 64, 128, 1024, 2048, 3072, 4096, 8192)
NKS = (
    (6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288),
    (5120, 5120), (5120, 4096), (25600, 5120), (5120, 12800),
    (2560, 5120), (5120, 2048), (12800, 5120), (5120, 6400),
)
SMOKE = ((1, 2560, 5120), (8, 24576, 4096), (1024, 4096, 4096))
ROW = re.compile(
    r"^INT8 Dispatch:.*?\bM=(\d+), N=(\d+), K=(\d+), "
    r"time: ([\d.]+) us, performance: ([\d.]+) TFLOPS"
)


def read_mygemm(directory, shapes):
    results = {}
    for n, k in dict.fromkeys((n, k) for _, n, k in shapes):
        file = directory / f"best_gemm.data.n{n}.k{k}"
        for line in file.read_text().splitlines():
            match = ROW.match(line)
            if not match:
                continue
            m, file_n, file_k = map(int, match.groups()[:3])
            key = m, file_n, file_k
            logged_us, tflops = map(float, match.groups()[3:])
            if (file_n, file_k) != (n, k) or key in results or logged_us <= 0:
                raise ValueError(f"{file}: unexpected or duplicate record {key}")
            results[key] = logged_us, tflops
    missing = set(shapes) - results.keys()
    if missing:
        raise ValueError(f"Missing mygemm results: {sorted(missing)}")
    return results


def benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale, iterations):
    m, k = a.shape
    n = weight.shape[0]
    b = weight.T
    stream.wait_stream(torch.cuda.current_stream(a.device))
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    with torch.cuda.stream(stream):
        op(out, a, b, a_scale, b_scale, None)
    stream.synchronize()

    # Sample rows and columns across the output. FP64 gives exact integer dots.
    ri = torch.linspace(0, m - 1, min(m, 8), device=a.device).long()
    ci = torch.linspace(0, n - 1, 64, device=a.device).long()
    dot = (a[ri].double() @ weight[ci].double().T).float()
    reference = ((dot * a_scale[ri, None]) * b_scale[None, ci]).bfloat16()
    torch.testing.assert_close(out[ri[:, None], ci[None, :]], reference, rtol=0.01, atol=0.001)
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    with torch.cuda.stream(stream):
        # Materialize the lazy event handles before collecting timed samples.
        for event in (*starts, *stops):
            event.record(stream)
        for _ in range(5):
            op(out, a, b, a_scale, b_scale, None)
        stream.synchronize()
        for start, stop in zip(starts, stops):
            cache.zero_()
            start.record(stream)
            op(out, a, b, a_scale, b_scale, None)
            stop.record(stream)
    stream.synchronize()
    us = sorted(start.elapsed_time(stop) * 1000 for start, stop in zip(starts, stops))
    samples = us[:max(1, math.floor(iterations * 0.95))]
    return sum(samples) / len(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--smoke", action="store_true", help="run three representative shapes")
    selection.add_argument("--shape", nargs=3, type=int, action="append", metavar=("M", "N", "K"))
    parser.add_argument("--mygemm-data", type=Path, help="optional mygemm best_gemm_data directory")
    parser.add_argument("--output", type=Path, default=Path("cutlass_int8.csv"))
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--list-shapes", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        shapes = SMOKE
    elif args.shape:
        shapes = tuple(dict.fromkeys(map(tuple, args.shape)))
    else:
        shapes = tuple((m, n, k) for n, k in NKS for m in MS)
    if args.iterations < 1 or any(min(m, n, k) < 1 or n % 16 or k % 16 for m,n,k in shapes):
        parser.error("positive shapes and iterations required, with N and K divisible by 16")
    if args.list_shapes:
        for shape in shapes:
            print(*shape)
        return
    baseline = read_mygemm(args.mygemm_data, shapes) if args.mygemm_data else {}

    import torch
    from vllm import _custom_ops  # noqa: F401  Registers vLLM's native CUDA ops.
    from importlib.metadata import version

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit("Select a Hopper SM90 GPU using CUDA_VISIBLE_DEVICES.")
    op = torch.ops._C.cutlass_scaled_mm
    print(f"{torch.cuda.get_device_name()} | torch {torch.__version__} | vLLM {version('vllm')}", flush=True)
    torch.manual_seed(42)
    device = torch.device("cuda")
    stream = torch.cuda.Stream()
    cache = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    fields = ["M", "N", "K", "cutlass_us", "cutlass_tflops"]
    if baseline:
        fields += ["mygemm_logged_us", "mygemm_logged_tflops", "mygemm_estimated_raw_us", "cutlass_speedup"]
    with args.output.open("w", newline="") as file, torch.inference_mode():
        writer = csv.writer(file)
        writer.writerow(fields)
        for n, k in dict.fromkeys((n, k) for _, n, k in shapes):
            weight = torch.randint(-128, 128, (n, k), device=device, dtype=torch.int8)
            b_scale = torch.rand(n, device=device, dtype=torch.float32).mul_(0.009).add_(0.001)
            for m, shape_n, shape_k in shapes:
                if (shape_n, shape_k) != (n, k):
                    continue
                a = torch.randint(-128, 128, (m, k), device=device, dtype=torch.int8)
                a_scale = torch.rand(m, device=device, dtype=torch.float32).mul_(0.009).add_(0.001)
                us = benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale, args.iterations)
                tflops = 2 * m * n * k / (us * 1e6)
                row = [m, n, k, f"{us:.6f}", f"{tflops:.6f}"]
                if baseline:
                    logged, mygemm_tflops = baseline[m,n,k]
                    # mygemm initializes dispatch_cost_us to -1.0 before adding timing.
                    raw = logged + 1.0
                    row.extend((logged, mygemm_tflops, f"{raw:.6f}", f"{raw / us:.6f}"))
                writer.writerow(row)
                file.flush()
                print(f"M={m} N={n} K={k}: {us:.3f} us, {tflops:.2f} TFLOPS", flush=True)


if __name__ == "__main__":
    main()
