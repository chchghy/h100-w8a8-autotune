#!/usr/bin/env python3
"""Compare the offline-best original, vLLM and native optimized mygemm on the same H100."""

import argparse
import csv
import ctypes as ct
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_cutlass_int8 import MS, NKS, benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--vllm-op", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", nargs=3, type=int, action="append", metavar=("M", "N", "K"))
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--sweep-native", action="store_true", help="include runtime V16 and earlier Scale dispatch")
    parser.add_argument("--retuned", action="store_true", help="include the selected shape-aware native policy")
    args = parser.parse_args()
    shapes = args.shape or [(m, n, k) for n, k in NKS for m in MS]
    if args.iterations < 1 or args.rounds < 1 or any(min(shape) <= 0 for shape in shapes):
        parser.error("shape dimensions, iterations and rounds must be positive")

    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        parser.error("select an H100 using CUDA_VISIBLE_DEVICES")
    torch.ops.load_library(str(args.vllm_op.resolve()))
    lib = ct.CDLL(str(args.library.resolve()))
    lib.mygemm_full_get_info.argtypes = [ct.c_int] * 4 + [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)]
    lib.mygemm_full_get_info.restype = ct.c_int
    lib.mygemm_full_run.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 7
    lib.mygemm_full_run.restype = ct.c_int
    lib.mygemm_fixed_best_last_error.restype = ct.c_char_p

    def check(status, shape):
        if status:
            raise RuntimeError(f"{shape}: {lib.mygemm_fixed_best_last_error().decode()}")

    requested = defaultdict(list)
    for m, n, k in dict.fromkeys(map(tuple, shapes)):
        requested[n, k].append(m)
    torch.manual_seed(42)
    device = torch.device("cuda")
    stream = torch.cuda.Stream()
    cache = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    modes = {"original": 0, "optimized": 1}
    if args.sweep_native:
        modes.update(runtime_v16=2, early_scale=3, wide_v16=4)
    if args.retuned:
        modes["retuned"] = 5
    cases = tuple(reversed((*modes, "vllm")))
    print(torch.cuda.get_device_properties(device), flush=True)
    with torch.inference_mode(), args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("M", "N", "K", "round", "backend", "route", "config", "workspace_bytes", "us", "tflops"))
        for (n, k), m_values in requested.items():
            weight = torch.randint(-128, 128, (n, k), dtype=torch.int8, device=device)
            b_scale = torch.rand(n, dtype=torch.float32, device=device).mul_(0.009).add_(0.001)
            for m in m_values:
                shape = m, n, k
                a = torch.randint(-128, 128, (m, k), dtype=torch.int8, device=device)
                a_scale = torch.rand(m, dtype=torch.float32, device=device).mul_(0.009).add_(0.001)
                candidates = {}
                for name, optimized in modes.items():
                    config = ct.create_string_buffer(256)
                    workspace_bytes = ct.c_size_t()
                    check(lib.mygemm_full_get_info(optimized, *shape, config, len(config), ct.byref(workspace_bytes)), shape)
                    text = config.value.decode("ascii")
                    route = "pingpong_scale" if text.endswith("_scale_broadcast") else (
                        "v16" if text.startswith("native_sm90_") else ("original" if optimized == 0 else "original_fallback"))
                    workspace = torch.empty(max(128, workspace_bytes.value), dtype=torch.uint8, device=device)
                    candidates[name] = (optimized, route, text, workspace_bytes.value, workspace)

                for rnd in range(args.rounds):
                    rotation = rnd % len(cases)
                    for name in cases[rotation:] + cases[:rotation]:
                        if name == "vllm":
                            route, config, workspace_bytes = "vllm", "cutlass_scaled_mm", ""
                            op = torch.ops._C.cutlass_scaled_mm
                        else:
                            optimized, route, config, workspace_bytes, workspace = candidates[name]

                            def op(output, input_a, input_b, scale_a, scale_b, bias):
                                addresses = (workspace.data_ptr(), input_a.data_ptr(), scale_a.data_ptr(),
                                             input_b.data_ptr(), scale_b.data_ptr(), output.data_ptr(),
                                             torch.cuda.current_stream(device).cuda_stream)
                                check(lib.mygemm_full_run(optimized, *shape, *map(ct.c_void_p, addresses)), shape)

                        us = benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale, args.iterations)
                        writer.writerow((*shape, rnd + 1, name, route, config, workspace_bytes,
                                         f"{us:.6f}", f"{2*m*n*k/(us*1e6):.6f}"))
                file.flush()
                print(f"M={m} N={n} K={k} optimized={candidates['optimized'][1]}", flush=True)


if __name__ == "__main__":
    main()
