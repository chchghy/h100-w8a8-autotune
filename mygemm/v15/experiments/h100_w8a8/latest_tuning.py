"""Generate, compile, and rank the latest H100 kernel at each tuning stage."""

import argparse
import importlib.util
import contextlib
import io
from functools import lru_cache
from itertools import product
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
STAGE_TOPK = (60, 30, 30, 10, 10, 10)
WARP_ROOT = PROJECT / 'warp/mygemm'
_spec = importlib.util.spec_from_file_location('warp_toolkit', WARP_ROOT / 'scripts/toolkit.py')
warp_toolkit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(warp_toolkit)


class WarpConfig(NamedTuple):
    mb: int
    nb: int
    mw: int
    nw: int
    grid: int = 0
    swizzle: int = 0
    split: int = 1
    slices: int = 1
    dynamic: int = 1
    slice_size: int = 128

    @property
    def mode(self):
        values = ((warp_toolkit.M_PER_BLOCK_CANDIDATES.index(self.mb), 7),
                  (warp_toolkit.N_PER_BLOCK_CANDIDATES.index(self.nb), 5),
                  (warp_toolkit.M_PER_WARP_CANDIDATES.index(self.mw), 5),
                  (warp_toolkit.N_PER_WARP_CANDIDATES.index(self.nw), 4),
                  (self.grid, 2), (self.swizzle, 2), (self.split - 1, 16),
                  (self.slices - 1, 8), (self.dynamic, 2), (self.slice_size // 128 - 1, 8))
        code = 0
        for value, radix in values:
            assert 0 <= value < radix
            code = code * radix + value
        return 1000000 + code


def family(config):
    if isinstance(config, WarpConfig):
        return 'warp_mma'
    if isinstance(config, SmallMTransposeConfig):
        return 'smallm_transpose'
    return 'wgmma'


@lru_cache(None)
def warp_candidates(stage, k, parents):
    if stage == 0:
        choices = (WarpConfig(*tile) for tile in product(
            warp_toolkit.M_PER_BLOCK_CANDIDATES, warp_toolkit.N_PER_BLOCK_CANDIDATES,
            warp_toolkit.M_PER_WARP_CANDIDATES, warp_toolkit.N_PER_WARP_CANDIDATES))
    else:
        splits, slices, sizes = warp_toolkit.k_search_space(k)
        def expand():
            for c in parents:
                # 0827's generated search uses dynamic=1; the fixed kernels below are not expanded.
                if not c.dynamic:
                    continue
                if stage == 1:
                    for count, size in product(slices, sizes):
                        yield c._replace(slices=count, slice_size=size)
                elif stage == 2:
                    for split in splits:
                        yield c._replace(split=split)
                elif stage == 3:
                    for grid in (0, 1):
                        yield c._replace(grid=grid)
                elif stage == 4:
                    # The 0827 mask leaves both grid and swizzle free at stage 4.
                    for grid, mask in product((0, 1), repeat=2):
                        yield c._replace(grid=grid, swizzle=mask)
        choices = expand()
    generated = {c for c in choices if warp_toolkit.valid_config(c, k)}
    generated.update(WarpConfig(*c) for c in warp_toolkit.stock_configs(k))
    return tuple(sorted(generated, key=lambda c: c.mode))


class Config(NamedTuple):
    tile_m: int
    tile_n: int
    tile_k: int = 128
    stages: int = 3
    tma_store: int = 0
    m_group: int = 0
    persistent: int = 0
    a_scale_policy: int = 0
    output_stages: int = 2
    cluster_m: int = 2

    @property
    def mode(self):
        # Stable across stage builds, distinct from the historical experiment modes.
        tile = (6 + self.tile_m // 64 - 1 if self.tile_n == 256
                else (self.tile_m // 64 - 1) * 3 + (32, 64, 128).index(self.tile_n))
        mainloop = ((tile * 2 + (self.tile_k == 256)) * 4 + self.stages - 3)
        original = 1000 + ((mainloop * 2 + self.tma_store) * 3 + self.m_group // 8) * 2 + min(self.persistent, 1)
        mode = ((original + 10000 * max(0, self.persistent - 1)) * 6
                + self.a_scale_policy * 2 + self.output_stages - 1)
        cluster_mode = {2: 0, 4: 8_000_000, 8: 9_000_000, 16: 11_000_000}[self.cluster_m]
        return mode + cluster_mode


class SmallMTransposeConfig(NamedTuple):
    variant: int

    @property
    def mode(self):
        return (10_000_000 + self.variant if self.variant < 10
                else 20_000_000 + self.variant - 10)

    @property
    def tile_m(self):
        return 64

    @property
    def tile_n(self):
        return 16 if self.variant < 10 else 8

    @property
    def tile_k(self):
        return 128 if self.variant % 10 < 5 else 256

    @property
    def stages(self):
        return 2 + self.variant % 5


class UnifiedConfig(NamedTuple):
    """A fixed existing unified-kernel dispatch, with no tunable parameters."""

    @property
    def mode(self):
        return 30_000_000

    @property
    def tile_m(self):
        # Unified M=128 dispatch executes one 64-row output tile per CTA.
        return 64

    @property
    def tile_n(self):
        return 128


def gen_gemm_func(stage, parents):
    if stage == 0:
        for tile_m in (64, 128):
            for tile_n in (32, 64, 128):
                if tile_m == 64 or tile_n == 128:
                    yield Config(tile_m, tile_n)
        yield UnifiedConfig()
        return

    for config in parents:
        if isinstance(config, UnifiedConfig):
            # This fixed dispatcher has no parameters to expand; keep it eligible
            # through every later stage and final retest.
            yield config
            continue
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
        elif stage == 5:
            if config.persistent:
                for a_scale_policy, output_stages in product((0, 1, 2), (1, 2)):
                    yield config._replace(a_scale_policy=a_scale_policy, output_stages=output_stages)
            else:
                yield config._replace(a_scale_policy=0, output_stages=2)
    if stage == 4:
        for tile_m in (64, 128):
            for tile_k in (128, 256):
                for stages in (3, 4, 5, 6):
                    for persistent in (1, 2, 3, 4):
                        yield Config(tile_m, 128, tile_k=tile_k, stages=stages,
                                     tma_store=1, persistent=persistent)
                        yield Config(tile_m, 128, tile_k=tile_k, stages=stages,
                                     tma_store=1, persistent=persistent, cluster_m=4)
                        yield Config(tile_m, 128, tile_k=tile_k, stages=stages,
                                     tma_store=1, persistent=persistent, cluster_m=8)
                        yield Config(tile_m, 128, tile_k=tile_k, stages=stages,
                                     tma_store=1, persistent=persistent, cluster_m=16)
        for stages in (4, 5):
            for persistent in (1, 2, 3, 4):
                for cluster_m in (2, 4, 8):
                    yield Config(64, 256, tile_k=128, stages=stages, tma_store=1,
                                 persistent=persistent, cluster_m=cluster_m)


def supports(config, shape):
    m, n, k = shape
    if isinstance(config, UnifiedConfig):
        # Match select_unified_path() in native_sm90_int8.cu. The candidate is
        # deliberately limited to M=128; this path selects Small64 below N=5120
        # and the 64x128 Wide path at/above N=5120.
        max_k = (2**31 - 1) // (128 * 128)
        if m != 128 or n <= 0 or n % 256 != 0 or k <= 0 or k > max_k or k % 256 != 0:
            return False
        tile_n = 64 if n < 5120 else 128
        if n // tile_n > 65535:
            return False
        return True
    if isinstance(config, SmallMTransposeConfig):
        if not (1 <= m <= 128 and n > 0 and n % 64 == 0 and 0 < k <= (2**31 - 1) // (128 * 128)
                and 0 <= config.variant < 20 and (config.variant < 10 or m <= 16)):
            return False
        return k % config.tile_k == 0
    tm, tn, tk, depth, store, group, persistent, a_scale_policy, output_stages, cluster_m = config
    if cluster_m not in (2, 4, 8, 16) or (not persistent and cluster_m != 2):
        return False
    if tn not in (32, 64, 128, 256):
        return False
    if cluster_m >= 8 and tn != 128:
        if tn != 256 or cluster_m == 16:
            return False
    if tn == 256 and (not persistent or tm != 64 or tk != 128 or depth not in (4, 5)
                      or not store or m < 1024 or n < 5120):
        return False
    m_tiles = (m + tm - 1) // tm
    n_tiles = n // tn
    if n % tn or k % tk or n_tiles > 65535 or k > (2**31 - 1) // (128 * 128):
        return False
    # Two operand arrays aligned to 128 B, two sets of stage barriers and one receiver.
    shared = ((tm + tn) * tk * depth + 16 * depth + 8 + 127) // 128 * 128
    if tn == 256:
        shared += 2 * tm * 64 * 2 + tn * 4
    if persistent and a_scale_policy == 1:
        shared += 2 * tm * 4
    if shared > 224 * 1024 or (store and (tn % 64 or 2 * tn > depth * tk)):
        return False
    if group and m_tiles * n_tiles > 2**31 - 1:
        return False
    if persistent:
        if tm == 64 and m % tm:
            return False
        if cluster_m > 2:
            jobs, pairs, cta_cap = clustered_launch_counts(m_tiles, n_tiles, cluster_m, 2)
            return m_tiles % cluster_m == 0 and jobs % 2 == 0 and pairs * cluster_m == cta_cap
        return m_tiles % 2 == 0 and m_tiles * n_tiles % 4 == 0
    return True


def clustered_launch_counts(m_tiles, n_tiles, cluster_m, consumer_groups):
    total_jobs = (m_tiles // cluster_m) * n_tiles
    total_pairs = total_jobs // consumer_groups
    launcher_cta_cap = m_tiles * n_tiles // consumer_groups
    return total_jobs, total_pairs, launcher_cta_cap


def warp_supports(c, shape):
    m, n, k = shape
    if not warp_toolkit.valid_config(c, k):
        return False
    # valid_config requires full K chunks, so the host padding workspace is zero.
    workspace = ((m * n * c.split * 4 + 127) // 128 * 128) if c.split > 1 else 0
    grid_y = (m + c.mb - 1) // c.mb if c.grid else (n + c.nb - 1) // c.nb
    return workspace <= (1 << 30) and grid_y <= 65535


def smallm_transpose_candidates(stage, parents, shape):
    m, n, k = shape
    if not (1 <= m <= 128 and n > 0 and n % 64 == 0 and 0 < k <= (2**31 - 1) // (128 * 128)):
        return ()
    candidates = (SmallMTransposeConfig(i) for i in range(20)) if stage == 0 else iter(parents)
    return tuple(c for c in candidates if supports(c, shape))


def make_plan(stage, shapes, retained, parent_file=None):
    parents = defaultdict(set)
    for (_, n, k), ranked in retained.items():
        parents[n, k].update(ranked)
    # Preserve the mother's explicit Config extraction and sort -u step.
    records = {" ".join(map(str, (n, k, family(c), c.mode, *c))) : c
               for (n, k), configs in parents.items() for c in configs}
    ordered = subprocess.check_output(['sort', '-u'], input=''.join(line + '\n' for line in records), text=True)
    if parent_file is not None:
        parent_file.write_text(ordered)
    parents = defaultdict(set)
    for line in ordered.splitlines():
        n, k = map(int, line.split()[:2])
        parents[n, k].add(records[line])
    result = {}
    for shape in shapes:
        m, n, k = shape
        native_parents = {c for c in parents[n, k] if family(c) == "wgmma"}
        warp_parents = tuple(sorted((c for c in parents[n, k] if family(c) == "warp_mma"), key=lambda c: c.mode))
        transpose_parents = {c for c in parents[n, k] if family(c) == "smallm_transpose"}
        native = (c for c in set(gen_gemm_func(stage, native_parents)) if supports(c, shape))
        result[shape] = sorted([*native,
                                *(c for c in warp_candidates(stage, k, warp_parents) if warp_supports(c, shape)),
                                *smallm_transpose_candidates(stage, transpose_parents, shape)], key=lambda c: c.mode)
    return result


def retain(previous, measured, stage_topk, m=None):
    merged = {}
    for name in ("warp_mma", "wgmma", "smallm_transpose"):
        kept = {c: us for c, us in previous.items() if family(c) == name}
        candidates = sorted((c for c in measured if family(c) == name), key=lambda c: (measured[c], c.mode))
        if candidates and m is not None:
            factor = 4 if m <= 512 else (2 if m <= 1024 else 1.5)
            candidates = [c for c in candidates if measured[c] <= measured[candidates[0]] * factor]
        for c in candidates[:stage_topk]:
            kept[c] = min(kept.get(c, float("inf")), measured[c])
        merged.update(sorted(kept.items(), key=lambda pair: (pair[1], pair[0].mode))[:RETAIN])
    return dict(sorted(merged.items(), key=lambda pair: (pair[1], pair[0].mode)))


def build_stage(plan, phase, library, work):
    configs = {config.mode: config for choices in plan.values() for config in choices}
    header = work / "latest_generated_candidates.inc"
    source = "".join(f"MYGEMM_LATEST_CANDIDATE({', '.join(map(str, (mode, *config)))})\n"
                     for mode, config in sorted(configs.items())
                     if family(config) == "wgmma" and not isinstance(config, UnifiedConfig))
    if not header.exists() or header.read_text() != source:
        header.write_text(source)
    warp_configs = {mode: c for mode, c in configs.items() if family(c) == "warp_mma"}
    warp_source = "".join(f"WARP_CANDIDATE({', '.join(map(str, (mode, *c)))})\n"
                          for mode, c in sorted(warp_configs.items()))
    (work / "latest_generated_warp.inc").write_text(warp_source)
    (work / f"{phase}.warp.inc").write_text(warp_source)
    templates = io.StringIO()
    with contextlib.redirect_stdout(templates):
        warp_toolkit.gen_reduce_func()
        for c in warp_configs.values():
            print(warp_toolkit.template_line(c))
    template_path = work / "warp_templates.data"
    template_path.write_text(templates.getvalue())
    codegen = work / "warp_code_gen"
    if codegen.exists():
        shutil.rmtree(codegen)
    subprocess.run([sys.executable, str(WARP_ROOT / "scripts/toolkit.py"), "split",
                    "--lines-per-file=4", "--template-file", str(template_path),
                    "--code-gen-dir", str(codegen)], check=True)
    subprocess.run(["cmake", "-S", str(HERE), "-B", str(library.parent),
                    f"-DMYGEMM_WARP_CODE_GEN_DIR={codegen}"], check=True)
    (work / f"{phase}.inc").write_text(source)
    stage_path = work / f"{phase}.json"
    by_mode = {shape: {config.mode for config in choices}
               for shape, choices in plan.items()}
    stage_path.write_text(json.dumps({",".join(map(str, shape)): sorted(modes)
                                     for shape, modes in by_mode.items() if modes}, indent=2) + "\n")
    meta_path = work / f"{phase}.heuristic.json"
    meta_path.write_text(json.dumps({mode: {'family': family(c), 'mb': c.mb if family(c) == 'warp_mma' else c.tile_m}
                                    for mode, c in configs.items()}))
    print(f"[latest autotune] {phase}: {len(configs)} templates, "
          f"{sum(map(len, by_mode.values()))} shape/config pairs", flush=True)
    jobs = min(16, int(os.environ.get("AUTOTUNE_JOBS", "8")))
    subprocess.run(["cmake", "--build", str(library.parent), "--target", "mygemm_latest", "-j", str(jobs)],
                   check=True)
    return configs, by_mode, stage_path, meta_path


def measure(plan, phase, library, work, raw_writer, raw_file, rounds, iterations):
    configs, by_mode, stage_path, meta_path = build_stage(plan, phase, library, work)
    raw_path = stage_path.with_suffix(".csv")
    heuristic_args = [] if phase == 'final' else ['--heuristic-meta', str(meta_path), '--heuristic-topk', str(STAGE_TOPK[0 if phase == 'base' else int(phase.split('_')[1])])]
    subprocess.run([sys.executable, "-u", str(HERE / "bench_full_ab.py"), "--library", str(library),
                    "--candidate-plan", str(stage_path), "--output", str(raw_path),
                    "--rounds", str(rounds), "--iterations", str(iterations), *heuristic_args], check=True)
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
                         "median_us", "tflops", "candidates", "family", "parameters"))
        for shape in shapes:
            timings_for_shape = timings[shape]
            config = min(timings_for_shape, key=lambda c: timings_for_shape[c][0])
            m, n, k = shape
            us, row = timings_for_shape[config]
            writer.writerow((*shape, config.mode, row["route"], row["config"],
                             row["workspace_bytes"], f"{us:.6f}", f"{2*m*n*k/(us*1e6):.6f}", counts[shape], family(config), json.dumps(config._asdict())))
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
    # A run owns a new result directory; never overwrite earlier measurements.
    results.mkdir(parents=True, exist_ok=False)
    fields = ("M", "N", "K", "round", "backend", "route", "config", "workspace_bytes", "us", "tflops", "stage")
    grouped = defaultdict(list)
    for shape in shapes:
        grouped[shape[1:]].append(shape)
    combined_winners = []
    with (results / "candidates.csv").open("w", newline="") as raw_file:
        raw_writer = csv.DictWriter(raw_file, fieldnames=fields)
        raw_writer.writeheader()
        for (n, k), nk_shapes in grouped.items():
            print(f"[autotune] N={n} K={k}: start ({len(nk_shapes)} M values)", flush=True)
            nk_results = results / f"n{n}.k{k}"
            work = nk_results / "stages"
            work.mkdir(parents=True)
            library = work / "cmake/libmygemm_latest.so"
            (work / "latest_generated_candidates.inc").touch()
            (work / "latest_generated_warp.inc").touch()
            templates = io.StringIO()
            with contextlib.redirect_stdout(templates):
                warp_toolkit.gen_reduce_func()
            template_path = work / "warp_templates.data"
            template_path.write_text(templates.getvalue())
            subprocess.run([sys.executable, str(WARP_ROOT / "scripts/toolkit.py"), "split",
                            "--lines-per-file=4", "--template-file", str(template_path),
                            "--code-gen-dir", str(work / "warp_code_gen")], check=True)
            subprocess.run(["cmake", "-S", str(HERE), "-B", str(library.parent), f"-DCMAKE_CUDA_COMPILER={nvcc}",
                            "-DMYGEMM_LATEST_ONLY=ON", f"-DMYGEMM_WARP_CODE_GEN_DIR={work / 'warp_code_gen'}",
                            "-DMYGEMM_NATIVE_SM90=pingpong_scale", f"-DMYGEMM_CUTLASS_ROOT={Path(cutlass).resolve()}",
                            "-DMYGEMM_PINGPONG_GRID_STRIDE=ON", "-DMYGEMM_PINGPONG_FULL_M_FASTPATH=ON",
                            "-DMYGEMM_PINGPONG_CLUSTER_FULL_B_MULTICAST=ON",
                            "-DMYGEMM_PINGPONG_MMA_PROLOGUE=ON", "-DMYGEMM_PINGPONG_SCALE_REGS=ON",
                            "-DMYGEMM_WGMMA_WAIT_FENCE=ON",
                            f"-DMYGEMM_GENERATED_TUNE_DIR={work}"], check=True)
            retained = {shape: {} for shape in nk_shapes}
            tested = {shape: set() for shape in nk_shapes}
            for stage, topk in enumerate(STAGE_TOPK):
                phase = f"stage_{stage}" if stage else "base"
                plan = make_plan(stage, nk_shapes, retained, work / f"{phase}.parents.txt")
                current = measure(plan, phase, library, work, raw_writer, raw_file, args.search_rounds, args.iterations)
                for shape in nk_shapes:
                    timings = current.get(shape, {})
                    tested[shape].update(timings)
                    retained[shape] = retain(retained[shape], {c: timing[0] for c, timing in timings.items()}, topk, shape[0])
                    if not retained[shape]:
                        raise RuntimeError(f"{phase}: no accepted configuration for {shape}")
                    m, n, k = shape
                    print(f"[select {phase}] M={m} N={n} K={k} measured={len(timings)} "
                          f"stage_topk={topk} merged_retained={len(retained[shape])}", flush=True)
                    for rank, (config, us) in enumerate(retained[shape].items(), 1):
                        parameters = " ".join(f"{name}={value}" for name, value in config._asdict().items())
                        print(f"[retained {phase}] rank={rank} M={m} N={n} K={k} "
                              f"mode={config.mode} {parameters} history_median={us:.3f} us "
                              f"performance={2*m*n*k/(us*1e6):.3f} TFLOPS", flush=True)
                (work / f"{phase}.top60.json").write_text(json.dumps({
                    ",".join(map(str, shape)): [{"mode": c.mode, "family": family(c), "config": c._asdict(), "us": us}
                                                for c, us in ranked.items()]
                    for shape, ranked in retained.items()
                }, indent=2) + "\n")
            final = {shape: [c for name in ("warp_mma", "wgmma", "smallm_transpose")
                             for c in [c for c in retained[shape] if family(c) == name][:3]]
                     for shape in nk_shapes}
            timings = measure(final, "final", library, work, raw_writer, raw_file, args.rounds, args.iterations)
            if any(set(timings.get(shape, {})) != set(final[shape]) for shape in nk_shapes):
                raise RuntimeError("final retest is missing a selected configuration")
            counts = {shape: len(tested[shape]) for shape in nk_shapes}
            write_winners(nk_results / "best_config.csv", nk_shapes, timings, counts)
            with (nk_results / "best_config.csv").open(newline="") as f:
                for row in csv.DictReader(f):
                    row['library'] = str(library.relative_to(results))
                    combined_winners.append(row)
            print(f"[autotune] N={n} K={k}: complete; results={nk_results}", flush=True)
    # Build a single final dispatch library containing all selected kernels.
    unified_work = results / "final_codegen"
    unified_work.mkdir()
    (unified_work / "latest_generated_candidates.inc").touch()
    (unified_work / "latest_generated_warp.inc").touch()
    templates = io.StringIO()
    with contextlib.redirect_stdout(templates):
        warp_toolkit.gen_reduce_func()
    (unified_work / "warp_templates.data").write_text(templates.getvalue())
    subprocess.run([sys.executable, str(WARP_ROOT / "scripts/toolkit.py"), "split", "--lines-per-file=4",
                    "--template-file", str(unified_work / "warp_templates.data"),
                    "--code-gen-dir", str(unified_work / "warp_code_gen")], check=True)
    unified_library = unified_work / "cmake/libmygemm_latest.so"
    subprocess.run(["cmake", "-S", str(HERE), "-B", str(unified_library.parent), f"-DCMAKE_CUDA_COMPILER={nvcc}",
                    "-DMYGEMM_LATEST_ONLY=ON", f"-DMYGEMM_WARP_CODE_GEN_DIR={unified_work / 'warp_code_gen'}",
                    "-DMYGEMM_NATIVE_SM90=pingpong_scale", f"-DMYGEMM_CUTLASS_ROOT={Path(cutlass).resolve()}",
                    "-DMYGEMM_PINGPONG_GRID_STRIDE=ON", "-DMYGEMM_PINGPONG_FULL_M_FASTPATH=ON",
                    "-DMYGEMM_PINGPONG_CLUSTER_FULL_B_MULTICAST=ON",
                    "-DMYGEMM_PINGPONG_MMA_PROLOGUE=ON", "-DMYGEMM_PINGPONG_SCALE_REGS=ON",
                    "-DMYGEMM_WGMMA_WAIT_FENCE=ON",
                    f"-DMYGEMM_GENERATED_TUNE_DIR={unified_work}"], check=True)
    winners_plan = {}
    for row in combined_winners:
        cfg = json.loads(row['parameters'])
        config = (WarpConfig(**cfg) if row['family'] == 'warp_mma' else
                  SmallMTransposeConfig(**cfg) if row['family'] == 'smallm_transpose' else
                  UnifiedConfig() if int(row['mode']) == UnifiedConfig().mode else Config(**cfg))
        if config.mode != int(row['mode']):
            raise ValueError('winner configuration does not match mode')
        winners_plan[(int(row['M']), int(row['N']), int(row['K']))] = [config]
        row['library'] = str(unified_library.relative_to(results))
    build_stage(winners_plan, 'winners', unified_library, unified_work)
    # Exercise the unified library independently; the helper checks sampled outputs.
    verified_path = unified_work / 'verification.csv'
    subprocess.run([sys.executable, '-u', str(HERE / 'bench_full_ab.py'), '--library', str(unified_library),
                    '--candidate-plan', str(unified_work / 'winners.json'), '--output', str(verified_path),
                    '--rounds', '1', '--iterations', '1'], check=True)
    with verified_path.open(newline='') as f:
        verified = {(int(r['M']), int(r['N']), int(r['K']), int(r['backend'].removeprefix('candidate_')))
                    for r in csv.DictReader(f)}
    expected = {(*shape, configs[0].mode) for shape, configs in winners_plan.items()}
    if verified != expected:
        raise RuntimeError('unified library verification did not cover all winners')
    with (results / "best_config.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=combined_winners[0].keys())
        writer.writeheader()
        writer.writerows(combined_winners)
    print(f"[latest autotune] completed {len(shapes)} shapes, results: {results}", flush=True)



if __name__ == "__main__":
    main()
