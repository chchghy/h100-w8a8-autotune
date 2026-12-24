#!/usr/bin/env python3
"""Model-guided candidate selection and H100 measurement for W8A8 GEMM."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
import experiments.h100_w8a8.latest_tuning as tune
from experiments.h100_w8a8.model_selector import ModelSelector


def generate_candidates(m, n, k, consumer_groups=2):
    """Build supported configs from latest_tuning's exact config/mode space."""
    if min(m, n, k) <= 0:
        raise ValueError("M, N and K must be positive")
    if consumer_groups not in (1, 2):
        raise ValueError("consumer_groups must be 1 or 2")
    shape = (m, n, k)
    warp = set(tune.warp_candidates(0, k, ()))
    # Accumulate the legal stage expansions while avoiding a full Cartesian sweep.
    for stage in (1, 2, 3, 4):
        warp.update(tune.warp_candidates(stage, k, tuple(warp)))
    result = {c for c in warp if tune.warp_supports(c, shape)}

    wgmma = set(tune.gen_gemm_func(0, ()))
    for stage in range(1, 6):
        wgmma.update(tune.gen_gemm_func(stage, tuple(wgmma)))
    for c in wgmma:
        if tune.family(c) == "wgmma" and tune.supports(c, shape, consumer_groups):
            result.add(c)
    persistent = set(tune.persistent_seed_candidates(tuple(wgmma), shape))
    persistent.update(tune.persistent_cluster_candidates(tuple(persistent)))
    persistent.update(tune.gen_gemm_func(5, tuple(persistent)))
    for c in persistent:
        if (tune.family(c) == "persistent_wgmma" and c.persistent in (1, 2)
                and c.a_scale_policy == 0 and tune.supports(c, shape, consumer_groups)):
            result.add(c)
    result.update(tune.smallm_transpose_candidates(0, (), shape))
    for c in (tune.UnifiedConfig(), tune.SplitK2Config()):
        if tune.supports(c, shape, consumer_groups):
            result.add(c)
    # Pipeline depth cannot exceed the available K tiles.
    return sorted((c for c in result if not hasattr(c, "stages") or
                   c.stages <= k // (c.tile_k if hasattr(c, "tile_k") else 128)),
                  key=lambda c: c.mode)


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shape", nargs=3, type=int, action="append", default=[], metavar=("M", "N", "K"))
    p.add_argument("--shapes-file", type=Path)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--zero-shot", action="store_true")
    p.add_argument("--thermal-aware", action="store_true")
    p.add_argument("--model", type=Path)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--vllm-op", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("model-autotune-results"))
    p.add_argument("--consumer-groups", type=int, choices=(1, 2), default=2)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None):
    p = _parser()
    a = p.parse_args(argv)
    if a.top_k < 1 or a.rounds < 1 or a.iterations < 1:
        p.error("top-k, rounds and iterations must be positive")
    shapes = [tuple(x) for x in a.shape]
    if a.shapes_file:
        try:
            with a.shapes_file.open(encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    line = line.split("#", 1)[0].strip()
                    if not line:
                        continue
                    try:
                        dims = [int(x) for x in line.replace(",", " ").split()]
                    except ValueError:
                        p.error(f"invalid shape on {a.shapes_file}:{line_no}")
                    if len(dims) != 3:
                        p.error(f"expected M N K on {a.shapes_file}:{line_no}")
                    shapes.append(tuple(dims))
        except OSError as exc:
            p.error(f"cannot read shapes file {a.shapes_file}: {exc}")
    shapes = list(dict.fromkeys(shapes))
    if not shapes:
        p.error("provide at least one --shape or --shapes-file shape")
    if any(min(s) <= 0 for s in shapes):
        p.error("shape dimensions must be positive")
    ktop = 1 if a.zero_shot else a.top_k
    model = a.model or PROJECT / "models" / ("v18_selector_thermal.json" if a.thermal_aware else "v18_selector_general.json")
    selector = ModelSelector.load(model)
    plan = {}
    for shape in shapes:
        candidates = generate_candidates(*shape, consumer_groups=a.consumer_groups)
        if not candidates:
            p.error(f"no legal candidates for shape {shape}")
        selected = selector.select_topk(*shape, candidates, top_k=ktop, diversify=True)
        if not selected:
            p.error(f"Layer 1 removed every candidate for shape {shape}")
        plan[shape] = selected
        print(f"M={shape[0]} N={shape[1]} K={shape[2]} candidates={len(candidates)} selected={len(selected)}")
        for rank, c in enumerate(selected, 1):
            print(f"  {rank}. mode={c.mode} family={tune.family(c)} config={c}")
    if a.dry_run:
        return 0
    # The source checkout does not ship the tuner CMake project; fail before creating
    # result files when this script is run away from the complete H100 source tree.
    if not (HERE / "CMakeLists.txt").is_file():
        p.error(f"{HERE / 'CMakeLists.txt'} is missing; run live tuning from the complete CUDA source checkout")
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    cutlass = os.environ.get("MYGEMM_CUTLASS_ROOT")
    if not nvcc or not cutlass:
        p.error("set NVCC (or put nvcc on PATH) and MYGEMM_CUTLASS_ROOT")
    a.output_dir = a.output_dir.resolve()
    a.output_dir.mkdir(parents=True, exist_ok=False)
    work = a.output_dir / "build"
    work.mkdir()
    library = work / "cmake/libmygemm_latest.so"
    (work / "latest_generated_candidates.inc").touch()
    (work / "latest_generated_warp.inc").touch()
    # Match latest_tuning.main's configure options before build_stage regenerates
    # the candidate templates and performs the configured build.
    import contextlib
    import io
    templates = io.StringIO()
    with contextlib.redirect_stdout(templates):
        tune.warp_toolkit.gen_reduce_func()
    template_path = work / "warp_templates.data"
    template_path.write_text(templates.getvalue())
    codegen = work / "warp_code_gen"
    subprocess.run([sys.executable, str(tune.WARP_ROOT / "scripts/toolkit.py"), "split",
                    "--lines-per-file=4", "--template-file", str(template_path),
                    "--code-gen-dir", str(codegen)], check=True)
    subprocess.run(["cmake", "-S", str(HERE), "-B", str(library.parent), f"-DCMAKE_CUDA_COMPILER={nvcc}",
                    "-DMYGEMM_LATEST_ONLY=ON", f"-DMYGEMM_WARP_CODE_GEN_DIR={codegen}",
                    "-DMYGEMM_NATIVE_SM90=pingpong_scale", f"-DMYGEMM_CUTLASS_ROOT={Path(cutlass).resolve()}",
                    "-DMYGEMM_PINGPONG_GRID_STRIDE=ON", "-DMYGEMM_PINGPONG_FULL_M_FASTPATH=ON",
                    "-DMYGEMM_PINGPONG_CLUSTER_FULL_B_MULTICAST=ON", "-DMYGEMM_PINGPONG_MMA_PROLOGUE=ON",
                    "-DMYGEMM_PINGPONG_SCALE_REGS=ON", "-DMYGEMM_PINGPONG_DIRECT_STAGE=ON",
                    "-DMYGEMM_PINGPONG_TRYWAIT=ON", "-DMYGEMM_PINGPONG_STMATRIX=ON", "-DMYGEMM_WGMMA_WAIT_FENCE=ON",
                    *tune.pingpong_consumer_cmake_args(a.consumer_groups),
                    f"-DMYGEMM_GENERATED_TUNE_DIR={work}"], check=True)
    phase = "model_selected"
    configs, _, candidate_plan, _ = tune.build_stage(plan, phase, library, work, a.consumer_groups)
    raw = a.output_dir / "candidates.csv"
    cmd = [sys.executable, "-u", str(HERE / "bench_full_ab.py"), "--library", str(library),
           "--candidate-plan", str(candidate_plan), "--output", str(raw), "--rounds", str(a.rounds),
           "--iterations", str(a.iterations)]
    if a.vllm_op:
        cmd += ["--vllm-op", str(a.vllm_op)]
    subprocess.run(cmd, check=True)
    records = defaultdict(lambda: defaultdict(list))
    with raw.open(newline="") as f:
        for row in csv.DictReader(f):
            records[tuple(int(row[x]) for x in ("M", "N", "K"))][row["backend"]].append(row)
    winners = {}
    for shape, choices in plan.items():
        winners[shape] = {}
        for c in choices:
            rows = records[shape].get(f"candidate_{c.mode}", [])
            if sorted(int(r["round"]) for r in rows) != list(range(1, a.rounds + 1)):
                raise RuntimeError(f"incomplete benchmark rounds for {shape}, mode {c.mode}")
            us = [float(r["us"]) for r in rows]
            if any(not (value > 0 and value < float("inf")) for value in us):
                raise RuntimeError(f"invalid benchmark latency for {shape}, mode {c.mode}: {us}")
            winners[shape][c] = (median(us), rows[0])
    tune.write_winners(a.output_dir / "best_config.csv", list(plan), winners,
                       {s: len(cs) for s, cs in plan.items()})
    if a.vllm_op:
        with (a.output_dir / "paired_vs_cutlass.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(("M", "N", "K", "round", "candidate_mode", "candidate_us", "cutlass_us", "speedup"))
            for shape, choices in plan.items():
                cutlass = records[shape].get("vllm", [])
                if sorted(int(r["round"]) for r in cutlass) != list(range(1, a.rounds + 1)):
                    raise RuntimeError(f"incomplete CUTLASS rounds for {shape}")
                if any(not (float(r["us"]) > 0 and float(r["us"]) < float("inf")) for r in cutlass):
                    raise RuntimeError(f"invalid CUTLASS latency for {shape}")
                best = min(choices, key=lambda c: median(float(r["us"]) for r in records[shape][f"candidate_{c.mode}"]))
                rows = {int(r["round"]): r for r in records[shape][f"candidate_{best.mode}"]}
                baselines = {int(r["round"]): r for r in cutlass}
                for rnd in range(1, a.rounds + 1):
                    row = rows[rnd]
                    base = float(baselines[rnd]["us"])
                    val = float(row["us"])
                    w.writerow((*shape, rnd, best.mode, f"{val:.6f}", f"{base:.6f}", f"{base/val:.6f}"))
    for shape, choices in winners.items():
        best = min(choices, key=lambda c: choices[c][0])
        print(f"Best M={shape[0]} N={shape[1]} K={shape[2]} mode={best.mode} "
              f"median={choices[best][0]:.3f} us config={best}")
    print(f"Completed {len(plan)} shapes; best configs: {a.output_dir / 'best_config.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
