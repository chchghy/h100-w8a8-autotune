#!/usr/bin/env python3
"""Benchmark cuDNN Graph W8A8 INT8 Matmul on H100."""

import argparse
import csv
import math
from pathlib import Path
from importlib.metadata import version

from bench_cutlass_int8 import MS, NKS, SMOKE, benchmark, read_mygemm


def read_cutlass(path, shapes):
    results = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = tuple(int(row[name]) for name in ("M", "N", "K"))
            us = float(row["cutlass_us"])
            if key in results or not math.isfinite(us) or us <= 0:
                raise ValueError(f"{path}: invalid or duplicate CUTLASS record {key}")
            results[key] = us
    missing = set(shapes) - results.keys()
    if missing:
        raise ValueError(f"Missing CUTLASS results: {sorted(missing)}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--smoke", action="store_true", help="run three representative shapes")
    selection.add_argument("--shape", nargs=3, type=int, action="append", metavar=("M", "N", "K"))
    parser.add_argument("--mygemm-data", type=Path, help="optional mygemm best_gemm_data directory")
    parser.add_argument("--cutlass-data", type=Path, help="optional CUTLASS CSV for direct comparison")
    parser.add_argument("--output", type=Path, default=Path("cudnn_int8.csv"))
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--list-shapes", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        shapes = SMOKE
    elif args.shape:
        shapes = tuple(dict.fromkeys(map(tuple, args.shape)))
    else:
        shapes = tuple((m, n, k) for n, k in NKS for m in MS)
    if args.iterations < 1 or any(min(m, n, k) < 1 or n % 16 or k % 16 for m, n, k in shapes):
        parser.error("positive shapes and iterations required, with N and K divisible by 16")
    if args.list_shapes:
        for shape in shapes:
            print(*shape)
        return

    mygemm = read_mygemm(args.mygemm_data, shapes) if args.mygemm_data else {}
    cutlass = read_cutlass(args.cutlass_data, shapes) if args.cutlass_data else {}

    import torch
    import cudnn

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit("Select a Hopper SM90 GPU using CUDA_VISIBLE_DEVICES.")
    if cudnn.backend_version() < 90000:
        raise SystemExit(f"cuDNN 9 or newer is required, found {cudnn.backend_version()}.")

    print(
        f"{torch.cuda.get_device_name()} | torch {torch.__version__} | "
        f"cuDNN {cudnn.backend_version()} | cuDNN Frontend {version('nvidia-cudnn-frontend')}",
        flush=True,
    )
    torch.manual_seed(42)
    device = torch.device("cuda")
    stream = torch.cuda.Stream(device=device)
    cudnn_handle = cudnn.create_handle()
    cache = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    data_type = cudnn.data_type
    fields = ["M", "N", "K", "cudnn_us", "cudnn_tflops", "cudnn_workspace_bytes"]
    if cutlass:
        fields += ["cutlass_us", "cudnn_speedup_vs_cutlass"]
    if mygemm:
        fields += ["mygemm_logged_us", "mygemm_logged_tflops", "mygemm_estimated_raw_us", "cudnn_speedup_vs_mygemm"]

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

                graph = cudnn.pygraph(
                    handle=cudnn_handle,
                    io_data_type=data_type.FLOAT,
                    intermediate_data_type=data_type.FLOAT,
                    compute_data_type=data_type.FLOAT,
                )
                a_desc = graph.tensor(
                    dim=[1, m, k], stride=[m * k, k, 1], data_type=data_type.INT8
                )
                b_desc = graph.tensor(
                    dim=[1, k, n], stride=[k * n, 1, k], data_type=data_type.INT8
                )
                a_scale_desc = graph.tensor(
                    dim=[1, m, 1], stride=[m, 1, 1], data_type=data_type.FLOAT
                )
                b_scale_desc = graph.tensor(
                    dim=[1, 1, n], stride=[n, n, 1], data_type=data_type.FLOAT
                )
                accum = graph.matmul(
                    a_desc, b_desc, compute_data_type=data_type.INT32
                ).set_data_type(data_type.INT32)
                scaled = graph.mul(
                    graph.mul(accum, a_scale_desc, compute_data_type=data_type.FLOAT),
                    b_scale_desc,
                    compute_data_type=data_type.FLOAT,
                ).set_data_type(data_type.BFLOAT16)
                scaled.set_output(True).set_dim([1, m, n]).set_stride([m * n, n, 1])
                graph.build([cudnn.heur_mode.A, cudnn.heur_mode.B, cudnn.heur_mode.FALLBACK])
                workspace_bytes = graph.get_workspace_size()
                workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
                variant_pack = None
                active_stream = None

                def op(output, input_a, input_b, input_a_scale, input_b_scale, bias):
                    nonlocal variant_pack, active_stream
                    current_stream = torch.cuda.current_stream(device).cuda_stream
                    if current_stream != active_stream:
                        cudnn.set_stream(cudnn_handle, current_stream)
                        active_stream = current_stream
                    if variant_pack is None:
                        variant_pack = {
                            a_desc: input_a,
                            b_desc: input_b,
                            a_scale_desc: input_a_scale,
                            b_scale_desc: input_b_scale,
                            scaled: output,
                        }
                    graph.execute(variant_pack, workspace, handle=cudnn_handle)

                us = benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale, args.iterations)
                tflops = 2 * m * n * k / (us * 1e6)
                row = [m, n, k, f"{us:.6f}", f"{tflops:.6f}", workspace_bytes]
                key = (m, n, k)
                if cutlass:
                    cutlass_us = cutlass[key]
                    row.extend((f"{cutlass_us:.6f}", f"{cutlass_us / us:.6f}"))
                if mygemm:
                    logged, mygemm_tflops = mygemm[key]
                    raw = logged + 1.0
                    row.extend((logged, mygemm_tflops, f"{raw:.6f}", f"{raw / us:.6f}"))
                writer.writerow(row)
                file.flush()
                print(f"M={m} N={n} K={k}: {us:.3f} us, {tflops:.2f} TFLOPS", flush=True)

    cudnn.destroy_handle(cudnn_handle)


if __name__ == "__main__":
    main()
