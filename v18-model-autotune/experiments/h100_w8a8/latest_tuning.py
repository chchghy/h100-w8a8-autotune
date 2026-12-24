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

RETAIN = 30
STAGE_SCHEDULE = (
    ("warp_mma", "base", 0, 30),
    ("wgmma", "base", 0, 8),
    ("wgmma_fixed", "fixed_path", 0, 1),
    ("smallm_transpose", "exhaustive", 0, 20),
    ("warp_mma", "k_slice", 1, 20),
    ("warp_mma", "k_split", 2, 20),
    ("warp_mma", "grid_layout", 3, 8),
    ("warp_mma", "n_swizzle", 4, 8),
    ("wgmma", "tile_k", 1, 8),
    ("wgmma", "pipeline_depth", 2, 8),
    ("wgmma", "tma_store", 3, 8),
    ("wgmma", "m_group", 4, 6),
    ("persistent_wgmma", "seed", "persistent_seed", 6),
    ("persistent_wgmma", "cluster_m", "persistent_cluster", 6),
    ("persistent_wgmma", "scale_output", 5, 6),
    ("wgmma_splitk", "split_k2", "split_k2", 1),
)
FAMILY_NAMES = tuple(dict.fromkeys(item[0] for item in STAGE_SCHEDULE))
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
    if isinstance(config, SplitK2Config):
        return 'wgmma_splitk'
    if isinstance(config, UnifiedConfig):
        return 'wgmma_fixed'
    if isinstance(config, Config) and config.persistent:
        return 'persistent_wgmma'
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
        stages_slot = min(self.stages, 6)
        mainloop = ((tile * 2 + (self.tile_k == 256)) * 4 + stages_slot - 3)
        original = 1000 + ((mainloop * 2 + self.tma_store) * 3 + self.m_group // 8) * 2 + min(self.persistent, 1)
        mode = ((original + 10000 * max(0, self.persistent - 1)) * 6
                + self.a_scale_policy * 2 + self.output_stages - 1)
        cluster_mode = {2: 0, 4: 8_000_000, 8: 9_000_000, 16: 11_000_000}[self.cluster_m]
        deep_stage_mode = 0 if self.stages <= 6 else 50_000_000 + (self.stages - 7) * 15_000_000
        return mode + cluster_mode + deep_stage_mode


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
                for output_stages in (1, 2):
                    yield config._replace(a_scale_policy=0, output_stages=output_stages)
            else:
                yield config._replace(a_scale_policy=0, output_stages=2)


class SplitK2Config(NamedTuple):
    """The existing fixed-shape WGMMA Split-K=2 implementation."""

    family_key: str = "wgmma_splitk"

    @property
    def mode(self):
        return 40_000_000

    @property
    def tile_m(self):
        return 64


def persistent_seed_candidates(parents, shape):
    m, n, _ = shape
    for config in parents:
        if not isinstance(config, Config) or config.persistent or config.m_group or not config.tma_store:
            continue
        if config.tile_n != 128:
            continue
        for persistent in (1, 2, 3, 4):
            yield config._replace(persistent=persistent, cluster_m=2, a_scale_policy=0, output_stages=2)
    # Deep-pipeline 64x128 persistent seeds (matching CUTLASS 9-stage M=128 regime) even when
    # non-persistent WGMMA preferred tma_store=0.
    if m >= 128 and m % 64 == 0:
        for stages in (6, 7, 8, 9):
            for persistent in (1, 2):
                yield Config(64, 128, tile_k=128, stages=stages, tma_store=1,
                             persistent=persistent, a_scale_policy=0, output_stages=1, cluster_m=2)
        for persistent in (1, 2):
            yield Config(64, 128, tile_k=256, stages=4, tma_store=1,
                         persistent=persistent, a_scale_policy=0, output_stages=1, cluster_m=2)
    # The existing 64x256 persistent route is a separately justified wide-N seed.
    if m >= 1024 and n >= 5120:
        for stages, persistent in product((4, 5), (1, 2, 3, 4)):
            yield Config(64, 256, tile_k=128, stages=stages, tma_store=1,
                         persistent=persistent, cluster_m=2)


def persistent_cluster_candidates(parents):
    for config in parents:
        for cluster_m in (2, 4, 8, 16):
            yield config._replace(cluster_m=cluster_m)


def supports(config, shape, consumer_groups=2):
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
    if isinstance(config, SplitK2Config):
        return shape in ((64, 5120, 12800), (128, 5120, 12800))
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
    # PingpongStorage only instantiates persistent WGMMA tiles at N=128 or 256.
    if persistent and tn not in (128, 256):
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
    if persistent:
        shared += output_stages * tm * 64 * 2
    if shared > 226 * 1024 or (store and (tn % 64 or 2 * tn > depth * tk)):
        return False
    if group and m_tiles * n_tiles > 2**31 - 1:
        return False
    if persistent:
        if consumer_groups not in (1, 2):
            return False
        if tm == 64 and m % tm:
            return False
        jobs, pairs, cta_cap = clustered_launch_counts(m_tiles, n_tiles, cluster_m, consumer_groups)
        return m_tiles % cluster_m == 0 and jobs % consumer_groups == 0 and pairs * cluster_m == cta_cap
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


def make_plan(family_name, stage, shapes, retained, parent_file=None, consumer_groups=2):
    parents = defaultdict(set)
    parent_family = ("wgmma" if family_name == "persistent_wgmma" and stage == "persistent_seed"
                     else family_name)
    for (_, n, k), ranked in retained.items():
        parents[n, k].update(c for c in ranked if family(c) == parent_family)
    # Keep the mother's explicit Config extraction and sort -u across M values.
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
        family_parents = tuple(sorted(parents[n, k], key=lambda c: c.mode))
        if family_name == "warp_mma":
            candidates = warp_candidates(stage, k, family_parents)
            result[shape] = sorted((c for c in candidates if warp_supports(c, shape)), key=lambda c: c.mode)
        elif family_name == "wgmma":
            candidates = gen_gemm_func(stage, family_parents)
            result[shape] = sorted({c for c in candidates if family(c) == family_name and supports(c, shape, consumer_groups)},
                                   key=lambda c: c.mode)
        elif family_name == "wgmma_fixed":
            candidates = (UnifiedConfig(),) if stage == 0 else family_parents
            result[shape] = [c for c in candidates if supports(c, shape, consumer_groups)]
        elif family_name == "smallm_transpose":
            candidates = smallm_transpose_candidates(stage, family_parents, shape)
            result[shape] = sorted(set(candidates), key=lambda c: c.mode)
        elif family_name == "persistent_wgmma":
            if stage == "persistent_seed":
                candidates = persistent_seed_candidates(family_parents, shape)
            elif stage == "persistent_cluster":
                candidates = persistent_cluster_candidates(family_parents)
            else:
                candidates = gen_gemm_func(stage, family_parents)
            result[shape] = sorted({c for c in candidates if family(c) == family_name and supports(c, shape, consumer_groups)},
                                   key=lambda c: c.mode)
        elif family_name == "wgmma_splitk":
            result[shape] = [SplitK2Config()] if stage == "split_k2" and supports(SplitK2Config(), shape) else []
        else:
            raise ValueError(f"unknown tuning family: {family_name}")
    return result


def retain(previous, measured, stage_topk, m=None):
    merged = {}
    for name in FAMILY_NAMES:
        kept = {c: latency for c, latency in previous.items() if family(c) == name}
        candidates = sorted((c for c in measured if family(c) == name),
                            key=lambda c: (measured[c][0], c.mode))
        if candidates and m is not None:
            factor = 4 if m <= 512 else (2 if m <= 1024 else 1.5)
            candidates = [c for c in candidates if measured[c][0] <= measured[candidates[0]][0] * factor]
        for c, (latency, _) in measured.items():
            if family(c) == name and c in kept:
                kept[c] = latency
        selected = list(candidates[:stage_topk])
        if name == "persistent_wgmma":
            seen_buckets = {(c.cluster_m, c.persistent == 2) for c in selected}
            for c in candidates[stage_topk:]:
                bucket = (c.cluster_m, c.persistent == 2)
                if bucket not in seen_buckets:
                    selected.append(c)
                    seen_buckets.add(bucket)
        for c in selected:
            if c not in kept:
                kept[c] = measured[c][0]
        merged.update(sorted(kept.items(), key=lambda pair: (pair[1], pair[0].mode))[:RETAIN])
    return dict(sorted(merged.items(), key=lambda pair: (pair[1], pair[0].mode)))


def select_final_candidates(retained_shape):
    """Select final candidates per family, preserving cluster/raster diversity for persistent_wgmma."""
    best_overall = min(retained_shape.values()) if retained_shape else None
    chosen = []
    for name in FAMILY_NAMES:
        if best_overall is not None and name == "warp_mma":
            fam_vals = [us for c, us in retained_shape.items() if family(c) == name]
            if fam_vals and min(fam_vals) > best_overall * 2.0:
                continue
        fam = [c for c in retained_shape if family(c) == name]
        if name != "persistent_wgmma":
            chosen.extend(fam[:3])
            continue
        # Deduplicate configs that only differ in a_scale_policy (identical under SCALE_REGS=ON).
        deduped = []
        seen_core = set()
        for c in fam:
            core = (c.tile_m, c.tile_n, c.tile_k, c.stages, c.tma_store, c.m_group,
                    c.persistent, c.output_stages, c.cluster_m)
            if core not in seen_core:
                seen_core.add(core)
                deduped.append(c)
        # First guarantee the best candidate for each distinct (cluster_m, is_raster) bucket,
        # and for cluster2 also preserve both Stages=5 and Stages=6 when available.
        picked = []
        seen_buckets = set()
        for c in deduped:
            bucket = (c.cluster_m, c.persistent == 2, c.stages if c.cluster_m == 2 else 0)
            if bucket not in seen_buckets:
                picked.append(c)
                seen_buckets.add(bucket)
            if len(picked) >= 8:
                break
        # Fill remaining slots up to 8 with the next fastest distinct configs.
        for c in deduped:
            if len(picked) >= 8:
                break
            if c not in picked:
                picked.append(c)
        chosen.extend(picked)
    return chosen


def pingpong_consumer_cmake_args(consumer_groups):
    if consumer_groups not in (1, 2):
        raise ValueError("consumer_groups must be 1 or 2")
    args = [f"-DMYGEMM_PINGPONG_CONSUMER_GROUPS={consumer_groups}"]
    if consumer_groups == 1:
        args.append("-DMYGEMM_PINGPONG_COMPACT_REGS=ON")
    return args


def build_stage(plan, phase, library, work, consumer_groups=2):
    configs = {config.mode: config for choices in plan.values() for config in choices}
    header = work / "latest_generated_candidates.inc"
    source = "".join(f"MYGEMM_LATEST_CANDIDATE({', '.join(map(str, (mode, *config)))})\n"
                     for mode, config in sorted(configs.items())
                     if family(config) in ("wgmma", "persistent_wgmma"))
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
                    f"-DMYGEMM_WARP_CODE_GEN_DIR={codegen}",
                    *pingpong_consumer_cmake_args(consumer_groups)], check=True)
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


def measure(plan, phase, heuristic_topk, library, work, raw_writer, raw_file, rounds, iterations, consumer_groups=2):
    configs, by_mode, stage_path, meta_path = build_stage(plan, phase, library, work, consumer_groups)
    raw_path = stage_path.with_suffix(".csv")
    heuristic_args = ([] if phase == 'final' or heuristic_topk is None else
                      ['--heuristic-meta', str(meta_path), '--heuristic-topk', str(heuristic_topk)])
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
            samples_us = [float(row["us"]) for row in rows]
            result[shape][configs[mode]] = (median(samples_us), rows[0])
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
    parser.add_argument("--consumer-groups", type=int, choices=(1, 2), default=2,
                        help="persistent pingpong consumer warpgroups (1 enables compact registers)")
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
    print(f"[autotune] persistent consumer_groups={args.consumer_groups}", flush=True)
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
                            "-DMYGEMM_PINGPONG_MMA_PROLOGUE=ON", "-DMYGEMM_PINGPONG_SCALE_REGS=ON", "-DMYGEMM_PINGPONG_DIRECT_STAGE=ON", "-DMYGEMM_PINGPONG_TRYWAIT=ON", "-DMYGEMM_PINGPONG_STMATRIX=ON",
                            "-DMYGEMM_WGMMA_WAIT_FENCE=ON",
                            *pingpong_consumer_cmake_args(args.consumer_groups),
                            f"-DMYGEMM_GENERATED_TUNE_DIR={work}"], check=True)
            retained = {shape: {} for shape in nk_shapes}
            tested = {shape: set() for shape in nk_shapes}
            for family_name, stage_label, stage, topk in STAGE_SCHEDULE:
                phase = f"{family_name}.{stage_label}"
                plan = make_plan(family_name, stage, nk_shapes, retained, work / f"{phase}.parents.txt",
                                 consumer_groups=args.consumer_groups)
                if not any(plan.values()):
                    print(f"[skip {phase}] no shape supports this route", flush=True)
                    continue
                current = measure(plan, phase, topk, library, work, raw_writer, raw_file, args.search_rounds,
                                  args.iterations, args.consumer_groups)
                for shape in nk_shapes:
                    timings = current.get(shape, {})
                    tested[shape].update(timings)
                    retained[shape] = retain(retained[shape], timings, topk, shape[0])
                    family_retained = [c for c in retained[shape] if family(c) == family_name]
                    if plan.get(shape) and not family_retained:
                        raise RuntimeError(f"{phase}: no accepted {family_name} configuration for {shape}")
                    m, n, k = shape
                    print(f"[select {phase}] M={m} N={n} K={k} measured={len(timings)} "
                          f"stage_topk={topk} family_retained={len(family_retained)}", flush=True)
                    for rank, (config, us) in enumerate(retained[shape].items(), 1):
                        if family(config) != family_name:
                            continue
                        parameters = " ".join(f"{name}={value}" for name, value in config._asdict().items())
                        print(f"[retained {phase}] rank={rank} M={m} N={n} K={k} "
                              f"mode={config.mode} {parameters} retained_median={us:.3f} us "
                              f"performance={2*m*n*k/(us*1e6):.3f} TFLOPS", flush=True)
                (work / f"{phase}.topk.json").write_text(json.dumps({
                    ",".join(map(str, shape)): [{"mode": c.mode, "family": family(c), "config": c._asdict(),
                                                 "median_us": us}
                                                for c, us in ranked.items() if family(c) == family_name]
                    for shape, ranked in retained.items()
                }, indent=2) + "\n")
            final = {shape: select_final_candidates(retained[shape]) for shape in nk_shapes}
            timings = measure(final, "final", None, library, work, raw_writer, raw_file,
                              args.rounds, args.iterations, args.consumer_groups)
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
                    "-DMYGEMM_PINGPONG_MMA_PROLOGUE=ON", "-DMYGEMM_PINGPONG_SCALE_REGS=ON", "-DMYGEMM_PINGPONG_DIRECT_STAGE=ON", "-DMYGEMM_PINGPONG_TRYWAIT=ON", "-DMYGEMM_PINGPONG_STMATRIX=ON",
                    "-DMYGEMM_WGMMA_WAIT_FENCE=ON",
                    *pingpong_consumer_cmake_args(args.consumer_groups),
                    f"-DMYGEMM_GENERATED_TUNE_DIR={unified_work}"], check=True)
    winners_plan = {}
    for row in combined_winners:
        cfg = json.loads(row['parameters'])
        config = (WarpConfig(**cfg) if row['family'] == 'warp_mma' else
                  SmallMTransposeConfig(**cfg) if row['family'] == 'smallm_transpose' else
                  SplitK2Config(**cfg) if row['family'] == 'wgmma_splitk' else
                  UnifiedConfig(**cfg) if row['family'] == 'wgmma_fixed' else Config(**cfg))
        if config.mode != int(row['mode']):
            raise ValueError('winner configuration does not match mode')
        winners_plan[(int(row['M']), int(row['N']), int(row['K']))] = [config]
        row['library'] = str(unified_library.relative_to(results))
    build_stage(winners_plan, 'winners', unified_library, unified_work, args.consumer_groups)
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
