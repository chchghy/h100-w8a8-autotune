#!/usr/bin/env python3
"""Benchmark fixed best mygemm W8A8 entries for N=K=4096 on an H100."""

import argparse
import csv
import ctypes
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DEFAULT_M = (1, 8, 64, 128, 1024, 8192)
N = K = 4096


def load_library(path):
    lib = ctypes.CDLL(str(path))
    lib.mygemm_fixed_best_get_info.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
                                                ctypes.POINTER(ctypes.c_size_t)]
    lib.mygemm_fixed_best_get_info.restype = ctypes.c_int
    lib.mygemm_fixed_best_run.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mygemm_fixed_best_run.restype = ctypes.c_int
    lib.mygemm_fixed_best_last_error.restype = ctypes.c_char_p
    return lib


def check_result(torch, out, a, weight, a_scale, b_scale):
    m = a.shape[0]
    ri = torch.linspace(0, m - 1, min(m, 8), device=a.device).long()
    ci = torch.linspace(0, N - 1, 64, device=a.device).long()
    dot = (a[ri].double() @ weight[ci].double().T).float()
    reference = ((dot * a_scale[ri, None]) * b_scale[None, ci]).bfloat16()
    torch.testing.assert_close(out[ri[:, None], ci[None, :]], reference, rtol=0.01, atol=0.001)


def dispatch(lib, m, workspace, a, a_scale, weight, b_scale, out, stream):
    status = lib.mygemm_fixed_best_run(
        m,
        ctypes.c_void_p(workspace.data_ptr()),
        ctypes.c_void_p(a.data_ptr()),
        ctypes.c_void_p(a_scale.data_ptr()),
        ctypes.c_void_p(weight.data_ptr()),
        ctypes.c_void_p(b_scale.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(stream.cuda_stream),
    )
    if status:
        message = lib.mygemm_fixed_best_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"mygemm dispatch failed for M={m}: {message}")


def info(lib, m):
    config = ctypes.create_string_buffer(256)
    workspace_bytes = ctypes.c_size_t()
    status = lib.mygemm_fixed_best_get_info(m, config, len(config), ctypes.byref(workspace_bytes))
    if status:
        message = lib.mygemm_fixed_best_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"cannot query M={m}: {message}")
    return config.value.decode("ascii"), workspace_bytes.value


def read_cutlass(path):
    rows = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = (int(row["M"]), int(row["N"]), int(row["K"]))
            rows[key] = (float(row["cutlass_us"]), float(row["cutlass_tflops"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, action="append", choices=DEFAULT_M,
                        help="M to benchmark; repeat to select multiple (default: all six)")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("mygemm_int8_4096.csv"))
    parser.add_argument("--cutlass-csv", type=Path,
                        help="optional same-card CUTLASS CSV to add comparison columns")
    parser.add_argument("--library", type=Path,
                        default=HERE / "build" / "cmake" / "libmygemm_fixed_best.so")
    parser.add_argument("--profile", action="store_true",
                        help="run and verify one GEMM API invocation; combine with one --m for ncu")
    args = parser.parse_args()
    selected = tuple(dict.fromkeys(args.m or DEFAULT_M))
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.profile and len(selected) != 1:
        parser.error("--profile requires exactly one --m")
    if not args.library.is_file():
        parser.error(f"shared library not found: {args.library}; run build.sh first")

    sys.path.insert(0, str(PROJECT_ROOT))
    from bench_cutlass_int8 import benchmark as cutlass_benchmark
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit("Select an H100 with CUDA_VISIBLE_DEVICES before running the baseline.")
    lib = load_library(args.library)
    torch.manual_seed(42)
    device = torch.device("cuda")
    stream = torch.cuda.Stream()
    cache = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    weight = torch.randint(-128, 128, (N, K), device=device, dtype=torch.int8)
    b_scale = torch.rand(N, device=device, dtype=torch.float32).mul_(0.009).add_(0.001)
    cutlass = read_cutlass(args.cutlass_csv) if args.cutlass_csv else {}
    if cutlass:
        missing = [(m, N, K) for m in selected if (m, N, K) not in cutlass]
        if missing:
            parser.error(f"CUTLASS CSV is missing selected shapes: {missing}")

    fields = ["M", "N", "K", "mygemm_config", "workspace_bytes", "mygemm_us", "mygemm_tflops"]
    if cutlass:
        fields += ["cutlass_us", "cutlass_tflops", "mygemm_over_cutlass_speedup"]

    with torch.inference_mode():
        if args.profile:
            m = selected[0]
            config, workspace_bytes = info(lib, m)
            a = torch.randint(-128, 128, (m, K), device=device, dtype=torch.int8)
            a_scale = torch.rand(m, device=device, dtype=torch.float32).mul_(0.009).add_(0.001)
            workspace = torch.empty(max(128, workspace_bytes), device=device, dtype=torch.uint8)
            out = torch.empty((m, N), device=device, dtype=torch.bfloat16)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                cache.zero_()
                dispatch(lib, m, workspace, a, a_scale, weight, b_scale, out, stream)
            stream.synchronize()
            check_result(torch, out, a, weight, a_scale, b_scale)
            print(f"verified one GEMM invocation: M={m} N={N} K={K} config={config} workspace={workspace_bytes}", flush=True)
            return

        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            for m in selected:
                config, workspace_bytes = info(lib, m)
                a = torch.randint(-128, 128, (m, K), device=device, dtype=torch.int8)
                a_scale = torch.rand(m, device=device, dtype=torch.float32).mul_(0.009).add_(0.001)
                workspace = torch.empty(max(128, workspace_bytes), device=device, dtype=torch.uint8)

                def op(output, input_a, input_b, scale_a, scale_b, bias):
                    del bias
                    current = torch.cuda.current_stream(input_a.device)
                    dispatch(lib, m, workspace, input_a, scale_a, input_b, scale_b, output, current)

                us = cutlass_benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale, args.iterations)
                tflops = 2 * m * N * K / (us * 1e6)
                row = [m, N, K, config, workspace_bytes, f"{us:.6f}", f"{tflops:.6f}"]
                if cutlass:
                    cutlass_us, cutlass_tflops = cutlass[m, N, K]
                    row.extend((f"{cutlass_us:.6f}", f"{cutlass_tflops:.6f}", f"{cutlass_us / us:.6f}"))
                writer.writerow(row)
                file.flush()
                print(f"M={m} N={N} K={K}: config={config}, {us:.3f} us, {tflops:.2f} TFLOPS", flush=True)


if __name__ == "__main__":
    main()
