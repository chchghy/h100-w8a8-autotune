#!/usr/bin/env python3
"""Compare the offline-best original, vLLM and native optimized mygemm on the same H100."""

import argparse
import csv
import ctypes as ct
import json
import re
import sys
from statistics import median
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_cutlass_int8 import MS, NKS, benchmark


def allocate_workspace(torch, candidates, device):
    # benchmark() synchronizes before returning, so serial candidates can reuse storage.
    size = max((spec[3] for spec in candidates.values()), default=0)
    return torch.empty(max(128, size), dtype=torch.uint8, device=device)


def planned_route(config_name, mode):
    """Classify a planned config by its name before considering its numeric mode."""
    if config_name.startswith("wgmma_splitk2_"):
        return "wgmma_split_k2"
    if config_name.startswith("wgmma_transpose_"):
        return "smallm_wgmma_transpose"
    if config_name.startswith("warp_mma_"):
        return "warp_mma"
    if config_name.startswith("native_sm90_fused_tune_"):
        return "wgmma"
    if config_name.startswith("native_sm90_unified_"):
        return "wgmma"
    # Keep compatibility with older planned WGMMA entries while preventing
    # cluster16's 11M namespace from being mistaken for a transpose mode.
    if mode >= 1000:
        return "wgmma"
    return None



class MotherHeuristic:
    def __init__(self, metadata, topk):
        self.metadata = {int(mode): spec for mode, spec in metadata.items()}
        if topk < 1 or any(spec.get("family") not in ("warp_mma", "wgmma", "wgmma_fixed",
                                                        "persistent_wgmma", "wgmma_splitk", "smallm_transpose")
                           or not isinstance(spec.get("mb"), int) or spec["mb"] < 1
                           for spec in self.metadata.values()):
            raise ValueError("invalid heuristic metadata or topk")
        self.topk = topk
        self.state = {}
        for family in {spec["family"] for spec in self.metadata.values()}:
            blocks = sorted({spec["mb"] for spec in self.metadata.values() if spec["family"] == family})
            self.state[family] = dict(blocks=blocks, minimum=blocks[0], maximum=blocks[0],
                                      previous=set(), tests=defaultdict(int), accepts=defaultdict(int))

    @staticmethod
    def warp_block_ok(m, mb):
        for end, low, high in ((8, 8, 8), (16, 8, 16), (24, 16, 24), (32, 24, 32),
                               (48, 32, 48), (80, 32, 64), (96, 32, 96)):
            if m <= end:
                return low <= mb <= high
        return mb >= 48

    def select(self, m, candidates):
        selected = {}
        for family, state in self.state.items():
            state["maximum"] = max(state["maximum"], next(
                (mb for mb in state["blocks"] if mb >= int(m * 1.5)), state["blocks"][-1]))
            legal = {name: spec for name, spec in candidates.items()
                     if self.metadata[spec[0]]["family"] == family}
            accepted = {}
            for name, spec in legal.items():
                mode = spec[0]
                mb = self.metadata[mode]["mb"]
                need = state["minimum"] <= mb <= state["maximum"] or mode in state["previous"]
                count, accepts = state["tests"][mode], state["accepts"][mode]
                limit = 4 if m <= 80 else 8 if m <= 256 else 12 if m <= 1024 else 16
                if not accepts and ((mb < state["maximum"] and count) or
                                    (mb == state["maximum"] and count >= limit)):
                    need = False
                if family == "warp_mma" and not self.warp_block_ok(m, mb):
                    need = False
                if need:
                    accepted[name] = spec
            print(f"[heuristic] M={m} family={family} legal={len(legal)} selected={len(accepted)} "
                  f"mb_range={state['minimum']}..{state['maximum']}", flush=True)
            if legal and not accepted:
                raise RuntimeError(f"M={m}: mother heuristic rejected all legal {family} candidates")
            selected.update(accepted)
        return selected

    def update(self, m, candidates, timings):
        coefficient = 4 if m <= 512 else 2 if m <= 1024 else 1.5
        for family, state in self.state.items():
            ranked = sorted(((timings[name], spec[0]) for name, spec in candidates.items()
                             if name in timings and self.metadata[spec[0]]["family"] == family))
            if not ranked:
                continue
            for _, mode in ranked:
                state["tests"][mode] += 1
            kept = [mode for us, mode in ranked[:self.topk] if us <= ranked[0][0] * coefficient]
            state["previous"] = set(kept)
            for mode in kept:
                state["accepts"][mode] += 1
            state["minimum"] = self.metadata[ranked[0][1]]["mb"]
            state["maximum"] = max(state["maximum"], next(
                (mb for mb in state["blocks"] if mb > state["minimum"]), state["minimum"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--vllm-op", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", nargs=3, type=int, action="append", metavar=("M", "N", "K"))
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--sweep-native", action="store_true", help="include runtime V16 and earlier Scale dispatch")
    parser.add_argument("--retuned", action="store_true", help="include the selected shape-aware native policy")
    parser.add_argument("--unified", action="store_true", help="benchmark one native CUDA kernel template for all shapes")
    parser.add_argument("--fused", action="store_true", help="include the unified CUDA template with persistent Pingpong")
    parser.add_argument("--hybrid-small", action="store_true", help="use offline best for most M<=16 cases, fused otherwise")
    parser.add_argument("--tune-output", type=Path, help="sweep explicit native configurations and write one winner per shape")
    parser.add_argument("--candidate-plan", type=Path, help="JSON map from M,N,K to exact candidate modes for one search stage")
    parser.add_argument("--heuristic-meta", type=Path, help="mode to family/mb JSON for mother M screening")
    parser.add_argument("--heuristic-topk", type=int, default=60)
    parser.add_argument("--cluster-n8-lib", type=Path,
                        help="also measure the isolated M=32 ClusterN=8 kernel")
    parser.add_argument("--split-k2-lib", type=Path,
                        help="also measure the isolated WGMMA Split-K=2 kernel")
    args = parser.parse_args()
    planned = args.candidate_plan is not None
    metadata = json.loads(args.heuristic_meta.read_text()) if args.heuristic_meta else None
    if metadata is not None and not planned:
        parser.error("--heuristic-meta requires --candidate-plan")
    if planned and (args.shape or args.tune_output or args.sweep_native or args.retuned
                   or args.unified or args.fused or args.hybrid_small):
        parser.error("--candidate-plan supplies exact shapes and modes; do not combine it with other selectors")
    if args.cluster_n8_lib and (not planned or args.heuristic_meta):
        parser.error("--cluster-n8-lib requires --candidate-plan and cannot use --heuristic-meta")
    if args.split_k2_lib and (not planned or args.heuristic_meta or args.cluster_n8_lib):
        parser.error("--split-k2-lib requires --candidate-plan and cannot be combined with other experiments")
    if not planned and not args.tune_output and not args.vllm_op:
        parser.error("--vllm-op is required for the comparison benchmark")
    if args.tune_output and args.tune_output.resolve() == args.output.resolve():
        parser.error("--tune-output and --output must be different files")
    plan = None
    if planned:
        try:
            plan = json.loads(args.candidate_plan.read_text(encoding="utf-8"))
            if not isinstance(plan, dict) or not plan:
                raise ValueError("candidate plan must be a nonempty JSON object")
            parsed = {}
            for key, modes in plan.items():
                if not isinstance(key, str) or not re.fullmatch(r"\d+,\d+,\d+", key):
                    raise ValueError(f"invalid shape key {key!r}, expected 'M,N,K'")
                shape = tuple(map(int, key.split(",")))
                if min(shape) <= 0 or not isinstance(modes, list) or any(
                    isinstance(mode, bool) or not isinstance(mode, int) or mode < 1000
                    for mode in modes
                ) or len(set(modes)) != len(modes):
                    raise ValueError(f"invalid or duplicate candidate modes for {key}")
                if shape in parsed:
                    raise ValueError(f"duplicate normalized shape {shape}")
                parsed[shape] = modes
            plan = parsed
        except (OSError, json.JSONDecodeError, ValueError) as error:
            parser.error(f"invalid --candidate-plan: {error}")
        shapes = list(plan)
    else:
        shapes = args.shape or [(m, n, k) for n, k in NKS for m in MS]
    if args.iterations < 1 or args.rounds < 1 or any(min(shape) <= 0 for shape in shapes):
        parser.error("shape dimensions, iterations and rounds must be positive")
    if args.cluster_n8_lib and set(shapes) != {(32, 5120, 6400), (32, 6144, 4096)}:
        parser.error("the M=32 ClusterN=8 experiment supports exactly (32,5120,6400) and (32,6144,4096)")
    if args.split_k2_lib and set(shapes) != {(64, 5120, 12800), (128, 5120, 12800)}:
        parser.error("the WGMMA Split-K=2 experiment supports exactly (64,5120,12800) and (128,5120,12800)")
    if args.tune_output and any(m not in MS or (n, k) not in NKS for m, n, k in shapes):
        parser.error("--tune-output requires shapes covered by the 288-shape offline best table")

    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        parser.error("select an H100 using CUDA_VISIBLE_DEVICES")
    if args.vllm_op:
        torch.ops.load_library(str(args.vllm_op.resolve()))
    lib = ct.CDLL(str(args.library.resolve()))
    lib.mygemm_full_get_info.argtypes = [ct.c_int] * 4 + [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)]
    lib.mygemm_full_get_info.restype = ct.c_int
    lib.mygemm_full_run.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 7
    lib.mygemm_full_run.restype = ct.c_int
    last_error = getattr(lib, "mygemm_latest_last_error", None) or lib.mygemm_fixed_best_last_error
    last_error.restype = ct.c_char_p
    cluster_n8 = None
    if args.cluster_n8_lib:
        cluster_n8 = ct.CDLL(str(args.cluster_n8_lib.resolve()))
        cluster_n8.mygemm_wgmma_cluster_n8_m32_run.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 6
        cluster_n8.mygemm_wgmma_cluster_n8_m32_run.restype = ct.c_int
    split_k2 = None
    if args.split_k2_lib:
        split_k2 = ct.CDLL(str(args.split_k2_lib.resolve()))
        split_k2.mygemm_wgmma_splitk2_run.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 7
        split_k2.mygemm_wgmma_splitk2_run.restype = ct.c_int

    if args.tune_output:
        lib.mygemm_full_tune_supports.argtypes = [ct.c_int] * 4
        lib.mygemm_full_tune_supports.restype = ct.c_int

    resource_cache = {}
    if planned:
        if not hasattr(lib, "mygemm_full_tune_resources_ok"):
            parser.error("shared library is missing mygemm_full_tune_resources_ok, rebuild the latest tuner")
        lib.mygemm_full_tune_resources_ok.argtypes = [ct.c_int]
        lib.mygemm_full_tune_resources_ok.restype = ct.c_int
        lib.mygemm_full_tune_supports.argtypes = [ct.c_int] * 4
        lib.mygemm_full_tune_supports.restype = ct.c_int

    def check(status, shape):
        if status:
            raise RuntimeError(f"{shape}: {last_error().decode()}")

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
    if args.unified:
        modes["unified"] = 6
    if args.fused:
        modes["fused"] = 7
    if args.hybrid_small:
        modes["hybrid_small"] = 8
    if args.tune_output:
        modes = {"original": 0, **{f"candidate_{mode}": mode for mode in range(10, 19)}}
    winners = []
    print(torch.cuda.get_device_properties(device), flush=True)
    with torch.inference_mode(), args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("M", "N", "K", "round", "backend", "route", "config", "workspace_bytes", "us", "tflops"))
        for (n, k), m_values in requested.items():
            heuristic = MotherHeuristic(metadata, args.heuristic_topk) if metadata is not None else None
            if heuristic:
                m_values = sorted(m_values)
            weight = torch.randint(-128, 128, (n, k), dtype=torch.int8, device=device)
            b_scale = torch.rand(n, dtype=torch.float32, device=device).mul_(0.009).add_(0.001)
            for m in m_values:
                workspace = None
                shape = m, n, k
                a = torch.randint(-128, 128, (m, k), dtype=torch.int8, device=device)
                a_scale = torch.rand(m, dtype=torch.float32, device=device).mul_(0.009).add_(0.001)
                candidates = {}
                candidate_specs = (
                    [("original" if mode == 0 else f"candidate_{mode}", mode) for mode in plan[shape]]
                    if planned else list(modes.items())
                )
                if planned:
                    for _, optimized in candidate_specs:
                        if optimized == 0:
                            continue
                        if not lib.mygemm_full_tune_supports(optimized, *shape):
                            raise RuntimeError(f"{shape}: mode {optimized} does not support this shape or is absent from the library")
                        if optimized not in resource_cache:
                            resource_cache[optimized] = lib.mygemm_full_tune_resources_ok(optimized)
                            if resource_cache[optimized] < 0:
                                check(-1, shape)
                            if resource_cache[optimized] == 0:
                                print(f"skip mode={optimized}: exceeds device kernel resources", flush=True)
                        if resource_cache[optimized] == 0:
                            continue
                for name, optimized in candidate_specs:
                    if planned and optimized and resource_cache[optimized] == 0:
                        continue
                    if args.tune_output and optimized and not lib.mygemm_full_tune_supports(optimized, *shape):
                        continue
                    config = ct.create_string_buffer(256)
                    workspace_bytes = ct.c_size_t()
                    check(lib.mygemm_full_get_info(optimized, *shape, config, len(config), ct.byref(workspace_bytes)), shape)
                    text = config.value.decode("ascii")
                    planned_kind = planned_route(text, optimized) if planned else None
                    if planned_kind is not None:
                        route = planned_kind
                    elif optimized >= 10:
                        route = "tune_pingpong" if "pingpong" in text else "tune_single_tile"
                    elif text.startswith("native_sm90_fused_"):
                        route = "fused_pingpong" if "pingpong" in text else "fused_single_tile"
                    elif optimized == 8:
                        route = "offline_best"
                    elif text.startswith("native_sm90_unified_"):
                        route = "unified_tma"
                    elif text.endswith("_scale_broadcast"):
                        route = "pingpong_scale"
                    elif text.startswith("native_sm90_"):
                        route = "v16"
                    else:
                        route = "original" if optimized == 0 else "original_fallback"
                    candidates[name] = (optimized, route, text, workspace_bytes.value)

                if cluster_n8 is not None:
                    candidates["cluster_n8"] = (
                        "cluster_n8", "cluster_n8", "64x64x256 TMA/WGMMA, ClusterN=8", 0)
                if split_k2 is not None:
                    candidates["split_k2"] = (
                        "split_k2", "wgmma_split_k2", "TMA/WGMMA TileK=256, two K partitions",
                        2 * m * n * 4)

                if heuristic:
                    candidates = heuristic.select(m, candidates)
                workspace = allocate_workspace(torch, candidates, device)

                def measure(cases, rounds):
                    if cases and m * n * k >= 4096 * 4096 * 4096:
                        warmup_calls = 3 if m >= 8192 else 1
                        for _ in range(warmup_calls):
                            time_case(cases[0], -1, None)
                    samples = defaultdict(list)
                    for rnd in range(rounds):
                        rotation = rnd % len(cases) if cases else 0
                        for name in cases[rotation:] + cases[:rotation]:
                            time_case(name, rnd, samples)
                    file.flush()
                    return {name: median(values) for name, values in samples.items()}

                def time_case(name, rnd, samples):
                    if name == "vllm":
                        route, config, workspace_bytes = "vllm", "cutlass_scaled_mm", ""
                        op = torch.ops._C.cutlass_scaled_mm
                    elif name == "cluster_n8":
                        _, route, config, workspace_bytes = candidates[name]

                        def op(output, input_a, input_b, scale_a, scale_b, bias):
                            status = cluster_n8.mygemm_wgmma_cluster_n8_m32_run(*shape,
                                ct.c_void_p(input_a.data_ptr()), ct.c_void_p(scale_a.data_ptr()),
                                ct.c_void_p(input_b.data_ptr()), ct.c_void_p(scale_b.data_ptr()),
                                ct.c_void_p(output.data_ptr()),
                                ct.c_void_p(torch.cuda.current_stream(device).cuda_stream))
                            if status:
                                raise RuntimeError(f"{shape}: ClusterN=8 kernel returned CUDA error {status}")
                    elif name == "split_k2":
                        _, route, config, workspace_bytes = candidates[name]

                        def op(output, input_a, input_b, scale_a, scale_b, bias):
                            status = split_k2.mygemm_wgmma_splitk2_run(*shape,
                                ct.c_void_p(workspace.data_ptr()), ct.c_void_p(input_a.data_ptr()),
                                ct.c_void_p(scale_a.data_ptr()), ct.c_void_p(input_b.data_ptr()),
                                ct.c_void_p(scale_b.data_ptr()), ct.c_void_p(output.data_ptr()),
                                ct.c_void_p(torch.cuda.current_stream(device).cuda_stream))
                            if status:
                                raise RuntimeError(f"{shape}: WGMMA Split-K=2 kernel returned CUDA error {status}")
                    else:
                        optimized, route, config, workspace_bytes = candidates[name]

                        def op(output, input_a, input_b, scale_a, scale_b, bias):
                            addresses = (workspace.data_ptr(), input_a.data_ptr(), scale_a.data_ptr(),
                                         input_b.data_ptr(), scale_b.data_ptr(), output.data_ptr(),
                                         torch.cuda.current_stream(device).cuda_stream)
                            check(lib.mygemm_full_run(optimized, *shape, *map(ct.c_void_p, addresses)), shape)

                    us = benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale, args.iterations)
                    if rnd < 0:
                        return
                    if (args.tune_output or planned) and name in candidates:
                        samples[name].append(us)
                    writer.writerow((*shape, rnd + 1, name, route, config, workspace_bytes,
                                     f"{us:.6f}", f"{2*m*n*k/(us*1e6):.6f}"))

                cases = (*candidates, "vllm") if args.vllm_op else tuple(candidates)
                medians = measure(cases, args.rounds)
                if heuristic:
                    heuristic.update(m, candidates, medians)
                if args.tune_output:
                    winner = min((name for name in medians if name in candidates), key=medians.__getitem__)
                    mode, route, config, workspace_bytes = candidates[winner]
                    winners.append((*shape, mode, route, config, workspace_bytes,
                                    f"{medians[winner]:.6f}", f"{2*m*n*k/(medians[winner]*1e6):.6f}", len(candidates)))
                    mode, _, config, _ = candidates[winner]
                    print(f"M={m} N={n} K={k} mode={mode} config={config} median={medians[winner]:.3f} us", flush=True)
                elif planned:
                    prefix = f"[plan {args.candidate_plan.stem}]"
                    print(f"{prefix} candidates M={m} N={n} K={k} "
                          f"proposed={len(plan[shape]) + (1 if cluster_n8 is not None else 0) + (1 if split_k2 is not None else 0)} measured={len(medians)} "
                          f"rounds={args.rounds} iterations={args.iterations}", flush=True)
                    for rank, name in enumerate(sorted(medians, key=medians.__getitem__), 1):
                        mode, route, config, workspace_bytes = candidates[name]
                        us = medians[name]
                        print(f"[candidate {args.candidate_plan.stem}] rank={rank} "
                              f"M={m} N={n} K={k} mode={mode} config={config} "
                              f"median={us:.3f} us performance={2*m*n*k/(us*1e6):.3f} TFLOPS "
                              f"workspace_bytes={workspace_bytes} route={route}", flush=True)
                    if medians:
                        winner = min(medians, key=medians.__getitem__)
                        print(f"{prefix} M={m} N={n} K={k} mode={candidates[winner][0]} median={medians[winner]:.3f} us", flush=True)
                    else:
                        print(f"{prefix} M={m} N={n} K={k} no resource-valid candidates", flush=True)
                else:
                    print(f"M={m} N={n} K={k} optimized={candidates['optimized'][1]}", flush=True)

    if args.tune_output:
        with args.tune_output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("M", "N", "K", "mode", "route", "config", "workspace_bytes",
                             "median_us", "tflops", "candidates"))
            writer.writerows(winners)


if __name__ == "__main__":
    main()
