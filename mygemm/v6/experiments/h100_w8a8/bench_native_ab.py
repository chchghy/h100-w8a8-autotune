#!/usr/bin/env python3
"""Pair native mygemm and vLLM CUDA-event timings on identical device buffers."""

import argparse
import csv
import sys
from pathlib import Path

from bench_mygemm import DEFAULT_M, K, N, PROJECT_ROOT, dispatch, info, load_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", nargs=2, action="append", required=True, metavar=("NAME", "LIBRARY"))
    parser.add_argument("--vllm-op", required=True, type=Path, help="vLLM _C_stable_libtorch extension")
    parser.add_argument("--m", type=int, action="append")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    shapes = tuple(dict.fromkeys(args.m or DEFAULT_M))
    names = [name for name, _ in args.candidate]
    if args.rounds < 1 or args.iterations < 1 or min(shapes) < 1:
        parser.error("rounds, iterations and M must be positive")
    if "vllm" in names or len(set(names)) != len(names):
        parser.error("candidate names must be unique and distinct from vllm")

    import torch

    sys.path.insert(0, str(PROJECT_ROOT))
    from bench_cutlass_int8 import benchmark

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        parser.error("select an H100 using CUDA_VISIBLE_DEVICES")
    torch.ops.load_library(str(args.vllm_op.resolve()))
    libraries = [(name, load_library(Path(path).resolve())) for name, path in args.candidate]
    torch.manual_seed(42)
    device = torch.device("cuda")
    stream = torch.cuda.Stream()
    cache = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    weight = torch.randint(-128, 128, (N, K), dtype=torch.int8, device=device)
    b_scale = torch.rand(N, device=device).mul_(0.009).add_(0.001)
    print(torch.cuda.get_device_properties(device), flush=True)
    with torch.inference_mode(), args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("M", "N", "K", "round", "backend", "config", "workspace_bytes", "us", "tflops"))
        for m in shapes:
            a = torch.randint(-128, 128, (m, K), dtype=torch.int8, device=device)
            a_scale = torch.rand(m, device=device).mul_(0.009).add_(0.001)
            candidates = []
            for name, library in libraries:
                config, workspace_bytes = info(library, m)
                workspace = torch.empty(max(128, workspace_bytes), device=device, dtype=torch.uint8)
                candidates.append((name, config, workspace_bytes, library, workspace))
            candidates.append(("vllm", "cutlass_scaled_mm", "", None, None))
            for round_index in range(args.rounds):
                next_candidate = round_index % len(candidates)
                order = candidates[next_candidate:] + candidates[:next_candidate]
                for name, config, workspace_bytes, library, workspace in order:
                    def op(output, a_input, b_input, a_scales, b_scales, bias):
                        if library is None:
                            torch.ops._C.cutlass_scaled_mm(output, a_input, b_input, a_scales, b_scales, bias)
                        else:
                            dispatch(library, m, workspace, a_input, a_scales, b_input, b_scales, output,
                                     torch.cuda.current_stream(device))

                    us = benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale, args.iterations)
                    writer.writerow((m, N, K, round_index + 1, name, config, workspace_bytes,
                                     f"{us:.6f}", f"{2 * m * N * K / (us * 1e6):.6f}"))
                    file.flush()
                    print(f"M={m} round={round_index + 1} {name} {us:.3f} us", flush=True)


if __name__ == "__main__":
    main()
