"""Generate, compile, and rank the latest H100 kernel at each tuning stage."""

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
from typing import NamedTuple


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from bench_cutlass_int8 import MS, NKS

RETAIN = 60
STAGE_TOPK = (60, 30, 30, 10, 10)


class Config(NamedTuple):
    tile_m: int
    tile_n: int
    tile_k: int = 128
    stages: int = 3
    tma_store: int = 0
    m_group: int = 0
    persistent: int = 0

    @property
    def mode(self):
        # Stable across stage builds, distinct from the historical experiment modes.
        tile = (self.tile_m // 64 - 1) * 3 + (32, 64, 128).index(self.tile_n)
        mainloop = ((tile * 2 + (self.tile_k == 256)) * 4 + self.stages - 3)
        return 1000 + ((mainloop * 2 + self.tma_store) * 3 + self.m_group // 8) * 2 + self.persistent


def gen_gemm_func(stage, parents):
    if stage == 0:
        for tile_m in (64, 128):
            for tile_n in (32, 64, 128):
                if tile_m == 64 or tile_n == 128:
                    yield Config(tile_m, tile_n)
        return

    for config in parents:
        if stage == 1:
            for tile_k in (128, 256):
                yield config._replace(tile_k=tile_k)
        elif stage == 2:
            for stages in (3, 4, 5, 6):
                yield config._replace(stages=stages)
        elif stage == 3:
            for tma_store in ((0, 1) if config.tile_n % 64 == 0 else (0,)):
                yield config._replace(tma_store=tma_store)
        elif stage == 4:
            yield config
            # Grouped raster is only exposed for the wide TMA-store path.
            if config.tile_m == config.tile_n == 128 and config.tma_store:
                for m_group in (8, 16):
                    yield config._replace(m_group=m_group)
    if stage == 4:
        yield Config(128, 128, stages=6, tma_store=1, persistent=1)


def supports(config, shape):
    m, n, k = shape
    tm, tn, tk, depth, store, group, persistent = config
    m_tiles = (m + tm - 1) // tm
    n_tiles = n // tn
    if n % tn or k % tk or n_tiles > 65535 or k > (2**31 - 1) // (128 * 128):
        return False
    # Two operand arrays aligned to 128 B, two sets of stage barriers and one receiver.
    shared = ((tm + tn) * tk * depth + 16 * depth + 8 + 127) // 128 * 128
    if shared > 224 * 1024 or (store and (tn % 64 or 2 * tn > depth * tk)):
        return False
    if group and m_tiles * n_tiles > 2**31 - 1:
        return False
    if persistent:
        return m_tiles % 2 == 0 and m_tiles * n_tiles % 4 == 0
    return True


def make_plan(stage, shapes, retained):
    parents = defaultdict(set)
    for (_, n, k), ranked in retained.items():
        parents[n, k].update(ranked)
    candidates = {
        nk: sorted(set(gen_gemm_func(stage, parents[nk])))
        for nk in dict.fromkeys((n, k) for _, n, k in shapes)
    }
    return {shape: [config for config in candidates[shape[1:]] if supports(config, shape)]
            for shape in shapes}


def retain(previous, measured, stage_topk):
    def rank(config):
        return measured[config], config.mode

    merged = dict(previous)
    for config in sorted(measured, key=rank)[:stage_topk]:
        merged[config] = min(merged.get(config, float("inf")), measured[config])
    return dict(sorted(merged.items(), key=lambda pair: (pair[1], pair[0].mode))[:RETAIN])


def measure(plan, phase, library, work, raw_writer, raw_file, rounds, iterations):
    configs = {config.mode: config for choices in plan.values() for config in choices}
    header = work / "latest_generated_candidates.inc"
    source = "".join(f"MYGEMM_LATEST_CANDIDATE({', '.join(map(str, (mode, *config)))})\n"
                     for mode, config in sorted(configs.items()))
    if not header.exists() or header.read_text() != source:
        header.write_text(source)
    (work / f"{phase}.inc").write_text(source)
    stage_path = work / f"{phase}.json"
    by_mode = {shape: {config.mode for config in choices}
               for shape, choices in plan.items()}
    stage_path.write_text(json.dumps({",".join(map(str, shape)): sorted(modes)
                                     for shape, modes in by_mode.items() if modes}, indent=2) + "\n")
    print(f"[latest autotune] {phase}: {len(configs)} templates, "
          f"{sum(map(len, by_mode.values()))} shape/config pairs", flush=True)
    jobs = min(16, int(os.environ.get("AUTOTUNE_JOBS", "8")))
    subprocess.run(["cmake", "--build", str(library.parent), "--target", "mygemm_latest", "-j", str(jobs)],
                   check=True)
    raw_path = stage_path.with_suffix(".csv")
    subprocess.run([sys.executable, "-u", str(HERE / "bench_full_ab.py"), "--library", str(library),
                    "--candidate-plan", str(stage_path), "--output", str(raw_path),
                    "--rounds", str(rounds), "--iterations", str(iterations)], check=True)
    samples = defaultdict(lambda: defaultdict(list))
    with raw_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            shape = tuple(int(row[axis]) for axis in ("M", "N", "K"))
            mode = int(row["backend"].removeprefix("candidate_"))
            if mode not in by_mode.get(shape, ()):
                raise ValueError(f"unexpected result for {shape}, mode {mode}")
            samples[shape][mode].append(row)
            raw_writer.writerow({**row, "stage": phase})
    raw_file.flush()

    result = {}
    for shape, modes in samples.items():
        result[shape] = {}
        for mode, rows in modes.items():
            if sorted(int(row["round"]) for row in rows) != list(range(1, rounds + 1)):
                raise ValueError(f"incomplete timing for {shape}, mode {mode}")
            us = median(float(row["us"]) for row in rows)
            result[shape][configs[mode]] = (us, rows[0])
    return result


def write_winners(path, shapes, timings, counts):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("M", "N", "K", "mode", "route", "config", "workspace_bytes",
                         "median_us", "tflops", "candidates"))
        for shape in shapes:
            timings_for_shape = timings[shape]
            config = min(timings_for_shape, key=lambda c: timings_for_shape[c][0])
            m, n, k = shape
            us, row = timings_for_shape[config]
            writer.writerow((*shape, config.mode, row["route"], row["config"],
                             row["workspace_bytes"], f"{us:.6f}", f"{2*m*n*k/(us*1e6):.6f}", counts[shape]))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=3, type=int, action="append", metavar=("M", "N", "K"))
    parser.add_argument("--rounds", type=int, default=10, help="final retest rounds")
    parser.add_argument("--search-rounds", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    shapes = list(dict.fromkeys(map(tuple, args.shape or [(m, n, k) for n, k in NKS for m in MS])))
    if any(m not in MS or (n, k) not in NKS for m, n, k in shapes):
        parser.error("requested shape is outside the default 288-shape tuning set")
    if min(args.rounds, args.search_rounds, args.iterations, int(os.environ.get("AUTOTUNE_JOBS", "8"))) < 1:
        parser.error("rounds, iterations and build jobs must be positive")
    nvcc = shutil.which(os.environ.get("NVCC", "nvcc"))
    cutlass = os.environ.get("MYGEMM_CUTLASS_ROOT")
    if not nvcc or not cutlass:
        parser.error("set NVCC (or put nvcc on PATH) and MYGEMM_CUTLASS_ROOT")
    default_build = Path(os.environ.get("MYGEMM_TUNE_BUILD_DIR", PROJECT / "build/latest-autotune"))
    results = Path(os.environ.get("MYGEMM_TUNE_RESULTS_DIR", default_build / "results")).resolve()
    work = results / "stages"
    # Each run owns its generated inputs, library and measurements.
    work.mkdir(parents=True)
    library = work / "cmake/libmygemm_latest.so"
    (work / "latest_generated_candidates.inc").touch()
    subprocess.run(["cmake", "-S", str(HERE), "-B", str(library.parent), f"-DCMAKE_CUDA_COMPILER={nvcc}",
                    "-DMYGEMM_LATEST_ONLY=ON",
                    "-DMYGEMM_NATIVE_SM90=pingpong_scale", f"-DMYGEMM_CUTLASS_ROOT={Path(cutlass).resolve()}",
                    f"-DMYGEMM_GENERATED_TUNE_DIR={work}"], check=True)

    retained = {shape: {} for shape in shapes}
    tested = {shape: set() for shape in shapes}
    with (results / "candidates.csv").open("w", newline="") as raw_file:
        fields = ("M", "N", "K", "round", "backend", "route", "config", "workspace_bytes", "us", "tflops", "stage")
        raw_writer = csv.DictWriter(raw_file, fieldnames=fields)
        raw_writer.writeheader()
        for stage, topk in enumerate(STAGE_TOPK):
            plan = make_plan(stage, shapes, retained)
            phase = f"stage_{stage}" if stage else "base"
            current = measure(plan, phase, library, work, raw_writer, raw_file, args.search_rounds, args.iterations)
            for shape in shapes:
                timings = current.get(shape, {})
                tested[shape].update(timings)
                retained[shape] = retain(retained[shape], {c: timing[0] for c, timing in timings.items()}, topk)
                if not retained[shape]:
                    raise RuntimeError(f"{phase}: no accepted latest configuration for {shape}")
                m, n, k = shape
                print(f"[select {phase}] M={m} N={n} K={k} "
                      f"measured={len(timings)} stage_topk={topk} "
                      f"stage_selected={min(topk, len(timings))} "
                      f"merged_retained={len(retained[shape])} retain_limit={RETAIN}", flush=True)
                for rank, (config, us) in enumerate(retained[shape].items(), 1):
                    parameters = " ".join(f"{name}={value}" for name, value in config._asdict().items())
                    print(f"[retained {phase}] rank={rank} M={m} N={n} K={k} "
                          f"mode={config.mode} {parameters} history_median={us:.3f} us "
                          f"performance={2*m*n*k/(us*1e6):.3f} TFLOPS", flush=True)
            (work / f"{phase}.top60.json").write_text(json.dumps({
                ",".join(map(str, shape)): [{"mode": config.mode, "config": config, "us": us}
                                            for config, us in ranked.items()]
                for shape, ranked in retained.items()
            }, indent=2) + "\n")
        final = {shape: [next(iter(retained[shape]))] for shape in shapes}
        timings = measure(final, "final", library, work, raw_writer, raw_file, args.rounds, args.iterations)
    if any(set(timings.get(shape, {})) != set(final[shape]) for shape in shapes):
        raise RuntimeError("final retest is missing a selected latest configuration")
    counts = {shape: len(tested[shape]) for shape in shapes}
    write_winners(results / "best_config.csv", shapes, timings, counts)
    print(f"[latest autotune] completed {len(shapes)} shapes, results: {results}", flush=True)


if __name__ == "__main__":
    main()
