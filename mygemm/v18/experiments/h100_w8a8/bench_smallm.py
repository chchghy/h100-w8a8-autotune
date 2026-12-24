#!/usr/bin/env python3
"""Tune a small-M DP4A GEMV path and compare its winners with V12 and vLLM CUTLASS."""

import argparse
import csv
import ctypes as ct
import json
import random
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_cutlass_int8 import benchmark

SHAPES_M = tuple(range(1, 17))
TILE_MS = (1, 2, 4, 8, 16)
N_PER_WARPS = (1, 2, 4, 8)
K_WORDS = (1, 2, 4)


def decode_mode(mode):
    if mode < 1000:
        k_words, payload = 1, mode
    elif mode < 2000:
        k_words, payload = 2, mode - 1000
    else:
        k_words, payload = 4, mode - 2000
    return k_words, payload // 16, payload % 16


def v12_modes(path, n, k):
    modes = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if int(row["N"]) == n and int(row["K"]) == k:
                m = int(row["M"])
                if m in modes:
                    raise ValueError(f"duplicate V12 best row for M={m}")
                modes[m] = int(row["mode"])
    missing = set(SHAPES_M) - modes.keys()
    if missing:
        raise ValueError(f"V12 best table is missing M values: {sorted(missing)}")
    return modes


def pointer(tensor):
    return ct.c_void_p(tensor.data_ptr())


def error_text(library):
    fn = getattr(library, "mygemm_latest_last_error", None)
    if fn is None:
        fn = getattr(library, "mygemm_fixed_best_last_error", None)
    if fn is None:
        return "no native error string"
    fn.restype = ct.c_char_p
    value = fn()
    return value.decode(errors="replace") if value else "unknown native error"


def v12_setup(path):
    library = ct.CDLL(str(path.resolve()))
    library.mygemm_full_get_info.argtypes = [ct.c_int] * 4 + [
        ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)
    ]
    library.mygemm_full_get_info.restype = ct.c_int
    library.mygemm_full_run.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 7
    library.mygemm_full_run.restype = ct.c_int
    return library


def dp4a_setup(path):
    library = ct.CDLL(str(path.resolve()))
    library.mygemm_smallm_dp4a_supports.argtypes = [ct.c_int] * 4
    library.mygemm_smallm_dp4a_supports.restype = ct.c_int
    library.mygemm_smallm_dp4a_run.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 6
    library.mygemm_smallm_dp4a_run.restype = ct.c_int
    return library


def cluster8_setup(path):
    library = ct.CDLL(str(path.resolve()))
    library.mygemm_smallm_wgmma_cluster8_run.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 6
    library.mygemm_smallm_wgmma_cluster8_run.restype = ct.c_int
    return library


def transpose_setup(path):
    library = ct.CDLL(str(path.resolve()))
    library.mygemm_smallm_wgmma_transpose_mode_run.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 6
    library.mygemm_smallm_wgmma_transpose_mode_run.restype = ct.c_int
    return library


def transpose_modes(m):
    return tuple(range(20 if m <= 16 else 10))


def transpose_config(mode):
    local = mode % 10
    tile_n = 8 if mode >= 10 else 16
    tile_k = 128 if local < 5 else 256
    stages = 2 + local % 5
    return f"C^T=B*A^T, Tile=64x{tile_n}x{tile_k}, Stages={stages}, WGMMA_WAIT_FENCE=1"


def candidate_modes(library, m, n, k):
    padded_m = 1 << (m - 1).bit_length()
    modes = []
    for k_words in K_WORDS:
        for tile_m in TILE_MS:
            if tile_m > padded_m:
                continue
            for n_per_warp in N_PER_WARPS:
                payload = tile_m * 16 + n_per_warp
                mode = payload if k_words == 1 else (1000 if k_words == 2 else 2000) + payload
                if library.mygemm_smallm_dp4a_supports(mode, m, n, k):
                    modes.append(mode)
    if not modes:
        raise RuntimeError(f"no DP4A candidates support M={m}, N={n}, K={k}")
    return modes


def reuse_search_modes(path, m, n, k, top_k):
    samples = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if (row["phase"] == "search" and row["backend"] == "dp4a"
                    and (int(row["M"]), int(row["N"]), int(row["K"])) == (m, n, k)):
                samples.setdefault(int(row["mode"]), []).append(float(row["latency_us"]))
    if not samples:
        raise ValueError(f"search file has no DP4A samples for M={m}, N={n}, K={k}")
    return sorted(samples, key=lambda mode: median(samples[mode]))[:top_k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dp4a-lib", type=Path, required=True)
    parser.add_argument("--cluster8-lib", type=Path,
                        help="optional earlier ClusterN=8 experiment")
    parser.add_argument("--transpose-lib", type=Path, required=True)
    parser.add_argument("--v12-lib", type=Path, required=True)
    parser.add_argument("--v12-best", type=Path, required=True)
    parser.add_argument("--vllm-op", type=Path, required=True)
    parser.add_argument("--n", type=int, default=5120)
    parser.add_argument("--k", type=int, default=6400)
    parser.add_argument("--m", type=int, action="append", dest="selected_m",
                        help="test only this M; repeat for a smoke subset (default: 1 through 16)")
    parser.add_argument("--search-rounds", type=int, default=2)
    parser.add_argument("--search-iterations", type=int, default=8)
    parser.add_argument("--verify-rounds", type=int, default=5)
    parser.add_argument("--verify-iterations", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--search-from", type=Path,
                        help="reuse DP4A search ranks from a prior raw CSV and only run paired verification")
    parser.add_argument("--v12-mode", type=int, action="append", default=[],
                        help="also benchmark this V12 WGMMA mode for every requested M")
    parser.add_argument("--v12-plan", type=Path,
                        help="JSON map of shape to V12 candidate modes, such as the final stage candidate plan")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.n, args.k, args.search_rounds, args.search_iterations,
           args.verify_rounds, args.verify_iterations, args.top_k) < 1:
        parser.error("shape and measurement counts must be positive")
    if args.n % 16 or args.k % 128:
        parser.error("this DP4A candidate set requires N divisible by 16 and K divisible by 128")
    m_values = tuple(dict.fromkeys(args.selected_m or SHAPES_M))
    if any(m not in SHAPES_M for m in m_values):
        parser.error("M values must be between 1 and 16")

    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        parser.error("select an H100 using CUDA_VISIBLE_DEVICES")
    torch.ops.load_library(str(args.vllm_op.resolve()))
    cutlass = torch.ops._C.cutlass_scaled_mm
    dp4a = dp4a_setup(args.dp4a_lib)
    cluster8 = cluster8_setup(args.cluster8_lib) if args.cluster8_lib else None
    transpose = transpose_setup(args.transpose_lib)
    v12 = v12_setup(args.v12_lib)
    saved_modes = v12_modes(args.v12_best, args.n, args.k)
    v12_plan = json.loads(args.v12_plan.read_text()) if args.v12_plan else {}

    device = torch.device("cuda")
    stream = torch.cuda.Stream()
    cache = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    rng = random.Random(20261208)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    print(f"GPU={torch.cuda.get_device_name()} N={args.n} K={args.k} output={args.output}", flush=True)

    with torch.inference_mode(), args.output.open("w", newline="") as raw_file, \
            summary_path.open("w", newline="") as summary_file:
        raw = csv.writer(raw_file)
        raw.writerow(("M", "N", "K", "phase", "round", "backend", "mode", "config",
                      "latency_us", "tflops"))
        summary = csv.writer(summary_file)
        summary.writerow(("M", "N", "K", "best_my_backend", "best_my_mode", "best_my_config",
                          "best_my_us", "v12_best_mode", "v12_best_us", "best_extra_v12_mode",
                          "best_extra_v12_us", "cluster8_us", "transpose_best_mode",
                          "transpose_best_config", "transpose_us", "cutlass_us", "mygemm_speedup_vs_cutlass"))

        for m in m_values:
            weight = torch.randint(-128, 128, (args.n, args.k), device=device, dtype=torch.int8)
            b_scale = torch.rand(args.n, device=device, dtype=torch.float32).mul_(0.009).add_(0.001)
            a = torch.randint(-128, 128, (m, args.k), device=device, dtype=torch.int8)
            a_scale = torch.rand(m, device=device, dtype=torch.float32).mul_(0.009).add_(0.001)
            shape = (m, args.n, args.k)

            v12_mode = saved_modes[m]
            info = ct.create_string_buffer(256)
            workspace_bytes = ct.c_size_t()
            status = v12.mygemm_full_get_info(v12_mode, *shape, info, len(info), ct.byref(workspace_bytes))
            if status:
                raise RuntimeError(f"V12 mode={v12_mode}, shape={shape}: {error_text(v12)}")
            workspace = torch.empty(max(128, workspace_bytes.value), device=device, dtype=torch.uint8)

            def make_v12_op(mode, mode_workspace):
                def invoke(output, input_a, input_b, scale_a, scale_b, bias):
                    status = v12.mygemm_full_run(mode, *shape, pointer(mode_workspace), pointer(input_a),
                        pointer(scale_a), pointer(input_b), pointer(scale_b), pointer(output),
                        ct.c_void_p(stream.cuda_stream))
                    if status:
                        raise RuntimeError(f"V12 mode={mode}, shape={shape}: {error_text(v12)}")
                return invoke

            def dp4a_op(mode):
                k_words, tile_m, n_per_warp = decode_mode(mode)
                config = f"M_TILE={tile_m}, N_PER_WARP={n_per_warp}, K_WORDS={k_words}"

                def invoke(output, input_a, input_b, scale_a, scale_b, bias):
                    status = dp4a.mygemm_smallm_dp4a_run(mode, *shape, pointer(input_a),
                        pointer(scale_a), pointer(input_b), pointer(scale_b), pointer(output),
                        ct.c_void_p(stream.cuda_stream))
                    if status:
                        raise RuntimeError(f"DP4A mode={mode}, shape={shape}: CUDA error {status}")
                return config, invoke

            if args.search_from:
                finalists = reuse_search_modes(args.search_from, m, args.n, args.k, args.top_k)
            else:
                candidates = candidate_modes(dp4a, m, args.n, args.k)
                rng.shuffle(candidates)
                scores = {mode: [] for mode in candidates}
                for rnd in range(args.search_rounds):
                    order = candidates[rnd % len(candidates):] + candidates[:rnd % len(candidates)]
                    for mode in order:
                        config, op = dp4a_op(mode)
                        us = benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale,
                                       args.search_iterations)
                        scores[mode].append(us)
                        raw.writerow((*shape, "search", rnd + 1, "dp4a", mode, config,
                                      f"{us:.6f}", f"{2*m*args.n*args.k/(us*1e6):.6f}"))
                    raw_file.flush()
                ranked = sorted(candidates, key=lambda mode: median(scores[mode]))
                finalists = ranked[:min(args.top_k, len(ranked))]

            verify = {f"dp4a_{mode}": (mode, dp4a_op(mode)[0], dp4a_op(mode)[1])
                      for mode in finalists}
            def cluster8_op():
                def invoke(output, input_a, input_b, scale_a, scale_b, bias):
                    status = cluster8.mygemm_smallm_wgmma_cluster8_run(*shape,
                        pointer(input_a), pointer(scale_a), pointer(input_b), pointer(scale_b),
                        pointer(output), ct.c_void_p(stream.cuda_stream))
                    if status:
                        raise RuntimeError(f"WGMMA ClusterN=8 {shape}: CUDA error {status}")
                return invoke

            if cluster8 is not None:
                verify["cluster8"] = (0, "WGMMA 64x64x256 Stages=4 ClusterN=8",
                                      cluster8_op())

            def transpose_op(mode):
                def invoke(output, input_a, input_b, scale_a, scale_b, bias):
                    status = transpose.mygemm_smallm_wgmma_transpose_mode_run(mode, *shape,
                        pointer(input_a), pointer(scale_a), pointer(input_b), pointer(scale_b),
                        pointer(output), ct.c_void_p(stream.cuda_stream))
                    if status:
                        raise RuntimeError(f"WGMMA transpose mode={mode} {shape}: CUDA error {status}")
                return invoke

            transpose_candidates = transpose_modes(m)
            transpose_scores = {mode: [] for mode in transpose_candidates}
            for rnd in range(args.search_rounds):
                offset = rnd % len(transpose_candidates)
                order = transpose_candidates[offset:] + transpose_candidates[:offset]
                for mode in order:
                    config = transpose_config(mode)
                    us = benchmark(torch, transpose_op(mode), stream, cache, a, weight,
                                   a_scale, b_scale, args.search_iterations)
                    transpose_scores[mode].append(us)
                    raw.writerow((*shape, "search", rnd + 1, "transpose", mode, config,
                                  f"{us:.6f}", f"{2*m*args.n*args.k/(us*1e6):.6f}"))
                raw_file.flush()
            transpose_finalists = sorted(transpose_candidates,
                key=lambda mode: median(transpose_scores[mode]))[:min(args.top_k, len(transpose_candidates))]
            for mode in transpose_finalists:
                verify[f"transpose_{mode}"] = (mode, transpose_config(mode), transpose_op(mode))
            verify["v12_best"] = (v12_mode, info.value.decode(), make_v12_op(v12_mode, workspace))
            extra_v12 = {}
            planned_v12_modes = v12_plan.get(f"{m},{args.n},{args.k}", [])
            for mode in dict.fromkeys([*args.v12_mode, *planned_v12_modes]):
                if mode == v12_mode:
                    continue
                extra_info = ct.create_string_buffer(256)
                extra_bytes = ct.c_size_t()
                status = v12.mygemm_full_get_info(mode, *shape, extra_info, len(extra_info), ct.byref(extra_bytes))
                if status:
                    print(f"[skip V12 mode] M={m} mode={mode}: {error_text(v12)}", flush=True)
                    continue
                extra_workspace = torch.empty(max(128, extra_bytes.value), device=device, dtype=torch.uint8)
                name = f"v12_mode_{mode}"
                extra_v12[name] = (mode, extra_info.value.decode(), make_v12_op(mode, extra_workspace))
            verify.update(extra_v12)
            verify["cutlass"] = (0, "vllm_cutlass_scaled_mm", cutlass)
            verify_scores = {name: [] for name in verify}
            names = list(verify)
            for rnd in range(args.verify_rounds):
                offset = rnd % len(names)
                order = names[offset:] + names[:offset]
                for name in order:
                    mode, config, op = verify[name]
                    us = benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale,
                                   args.verify_iterations)
                    verify_scores[name].append(us)
                    raw.writerow((*shape, "verify", rnd + 1, name, mode, config,
                                  f"{us:.6f}", f"{2*m*args.n*args.k/(us*1e6):.6f}"))
                raw_file.flush()

            best_name = min((name for name in verify if name.startswith(
                ("dp4a_", "v12_", "cluster8", "transpose_"))),
                            key=lambda name: median(verify_scores[name]))
            best_mode, best_config, _ = verify[best_name]
            best_us = median(verify_scores[best_name])
            v12_us = median(verify_scores["v12_best"])
            cluster8_us = median(verify_scores["cluster8"]) if cluster8 is not None else ""
            best_transpose_name = min((name for name in verify if name.startswith("transpose_")),
                                      key=lambda name: median(verify_scores[name]))
            transpose_mode = verify[best_transpose_name][0]
            transpose_us = median(verify_scores[best_transpose_name])
            cutlass_us = median(verify_scores["cutlass"])
            speedup = cutlass_us / best_us
            best_extra = min(extra_v12, key=lambda name: median(verify_scores[name])) if extra_v12 else ""
            summary.writerow((m, args.n, args.k, best_name, best_mode, best_config, f"{best_us:.6f}",
                              v12_mode, f"{v12_us:.6f}",
                              extra_v12[best_extra][0] if best_extra else "",
                              f"{median(verify_scores[best_extra]):.6f}" if best_extra else "",
                              f"{cluster8_us:.6f}" if cluster8_us != "" else "",
                              transpose_mode, transpose_config(transpose_mode), f"{transpose_us:.6f}",
                              f"{cutlass_us:.6f}", f"{speedup:.6f}"))
            summary_file.flush()
            cluster8_text = f"ClusterN8={cluster8_us:.3f} us; " if cluster8 is not None else ""
            print(f"[small-M] M={m} best={best_name} {best_us:.3f} us; "
                  f"transpose-best={transpose_mode} {transpose_us:.3f} us; "
                  f"V12-best={v12_us:.3f} us; CUTLASS={cutlass_us:.3f} us; "
                  f"transpose={transpose_us:.3f} us; {cluster8_text}speedup={speedup:.3f}x", flush=True)

    print(f"Raw measurements: {args.output}\nSummary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
