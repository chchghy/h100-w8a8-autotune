import unittest
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
from itertools import product

import latest_tuning
from bench_smallm import transpose_config, transpose_modes
from latest_tuning import (Config, SmallMTransposeConfig, STAGE_TOPK, family, gen_gemm_func,
                           clustered_launch_counts, make_plan, retain, smallm_transpose_candidates, supports)


class LatestTuningTest(unittest.TestCase):
    def test_smallm_bench_keeps_old_modes_and_enumerates_n8(self):
        self.assertEqual(transpose_modes(1), tuple(range(20)))
        self.assertEqual(transpose_modes(16), tuple(range(20)))
        self.assertEqual(transpose_modes(17), tuple(range(10)))
        self.assertIn("Tile=64x16x128", transpose_config(0))
        self.assertIn("Tile=64x8x128", transpose_config(10))
        self.assertIn("Tile=64x8x256, Stages=6", transpose_config(19))

    def test_smallm_transpose_supports_aligned_runtime_shapes(self):
        shape = (1, 5120, 6400)
        configs = smallm_transpose_candidates(0, (), shape)
        self.assertEqual([config.variant for config in configs], list(range(20)))
        self.assertEqual([config.mode for config in configs[:10]], list(range(10_000_000, 10_000_010)))
        self.assertEqual([config.mode for config in configs[10:]], list(range(20_000_000, 20_000_010)))
        self.assertTrue(all(family(config) == "smallm_transpose" for config in configs))
        self.assertTrue(all(supports(config, shape) for config in configs))
        for m in (1, 8, 9, 16):
            small_m_configs = smallm_transpose_candidates(0, (), (m, 5120, 6400))
            self.assertEqual(len(small_m_configs), 20)
            self.assertTrue(all(config.tile_n == 8 for config in small_m_configs[10:]))
        self.assertFalse(supports(SmallMTransposeConfig(10), (17, 5120, 6400)))
        self.assertEqual(len(smallm_transpose_candidates(0, (), (17, 5120, 6400))), 10)
        broader_shape = (64, 2560, 5120)
        broader = smallm_transpose_candidates(0, (), broader_shape)
        self.assertEqual([config.variant for config in broader], list(range(10)))
        self.assertTrue(all(supports(config, broader_shape) for config in broader))
        for m in (65, 128):
            candidates = smallm_transpose_candidates(0, (), (m, 5120, 6400))
            self.assertEqual([config.variant for config in candidates], list(range(10)))
            self.assertTrue(all(config.tile_n == 16 for config in candidates))
        self.assertFalse(smallm_transpose_candidates(0, (), (129, 5120, 6400)))
        self.assertFalse(smallm_transpose_candidates(0, (), (1, 5121, 6400)))
        partial_k = smallm_transpose_candidates(0, (), (1, 5120, 384))
        self.assertEqual([config.variant for config in partial_k], [*range(5), *range(10, 15)])
        self.assertFalse(supports(SmallMTransposeConfig(5), (1, 5120, 384)))
        self.assertFalse(supports(SmallMTransposeConfig(15), (1, 5120, 384)))
        self.assertFalse(smallm_transpose_candidates(0, (), (1, 5120, 390)))
        self.assertFalse(smallm_transpose_candidates(0, (), (1, 5120, 131072)))
        self.assertEqual(smallm_transpose_candidates(1, configs[:3], shape), configs[:3])
        self.assertEqual(smallm_transpose_candidates(1, configs, (16, 5120, 6400)), configs)
        self.assertEqual(smallm_transpose_candidates(1, configs, (128, 5120, 6400)), configs[:10])
        retained = retain({}, {config: 21.0 + config.variant / 10 for config in configs}, 60, m=1)
        self.assertEqual(set(retained), set(configs))

    def test_full_pipeline_needs_only_latest_candidates(self):
        calls = []

        def run(command, check):
            calls.append(command)
            if "--candidate-plan" not in command:
                return
            plan_path = Path(command[command.index("--candidate-plan") + 1])
            plan = json.loads(plan_path.read_text())
            path = Path(command[command.index("--output") + 1])
            rounds = int(command[command.index("--rounds") + 1])
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("M", "N", "K", "round", "backend", "route", "config",
                                 "workspace_bytes", "us", "tflops"))
                for shape, modes in plan.items():
                    self.assertTrue(all(mode >= 1000 for mode in modes))
                    if plan_path.stem == "final":
                        self.assertTrue(any(mode >= 1000000 for mode in modes))
                        self.assertTrue(any(mode < 1000000 for mode in modes))
                    for mode in modes:
                        for rnd in range(1, rounds + 1):
                            writer.writerow((*shape.split(","), rnd, f"candidate_{mode}", "latest_native",
                                             str(mode), 0, mode / 100, 1))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"NVCC": sys.executable, "MYGEMM_CUTLASS_ROOT": str(root),
                   "MYGEMM_TUNE_RESULTS_DIR": str(root / "results")}
            args = ["latest_tuning.py", "--shape", "1", "4096", "4096", "--shape", "8192", "4096", "4096",
                    "--rounds", "2", "--search-rounds", "1", "--iterations", "1"]
            # The isolated project has no original source, best table, or generated dispatcher.
            with patch.dict(os.environ, env), patch.object(sys, "argv", args), \
                    patch.object(latest_tuning, "PROJECT", root), \
                    patch.object(latest_tuning.subprocess, "check_output", side_effect=lambda cmd, input, text: ''.join(x + '\n' for x in sorted(set(input.splitlines())))), \
                    patch.object(latest_tuning.subprocess, "run", run), contextlib.redirect_stdout(io.StringIO()):
                latest_tuning.main()
            self.assertEqual(sum("--build" in command for command in calls), len(STAGE_TOPK) + 2)
            self.assertTrue(any("-DMYGEMM_LATEST_ONLY=ON" in command for command in calls))
            self.assertFalse(any("prepare_codegen.py" in " ".join(command) for command in calls))
            with (root / "results/best_config.csv").open() as stream:
                winners = list(csv.DictReader(stream))
            self.assertEqual(len(winners), 2)
            self.assertTrue(all(int(row["mode"]) >= 1000 for row in winners))
            self.assertTrue(all(row['library'] == 'final_codegen/cmake/libmygemm_latest.so' for row in winners))
            final_plan = json.loads((root / 'results/final_codegen/winners.json').read_text())
            self.assertEqual({f"{r['M']},{r['N']},{r['K']}": [int(r['mode'])] for r in winners}, final_plan)
            self.assertFalse((root / "results/best_latest_config.csv").exists())

    def test_per_nk_stage_order(self):
        calls = []
        def run(command, check):
            if '--candidate-plan' not in command:
                return
            plan = Path(command[command.index('--candidate-plan') + 1])
            calls.append((plan.parent.parent.name, plan.stem))
            rounds = int(command[command.index('--rounds') + 1])
            with Path(command[command.index('--output') + 1]).open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('M','N','K','round','backend','route','config','workspace_bytes','us','tflops'))
                for shape, modes in json.loads(plan.read_text()).items():
                    for mode in modes:
                        for rnd in range(1, rounds + 1):
                            writer.writerow((*shape.split(','), rnd, f'candidate_{mode}', 'test', str(mode), 0, 1, 1))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {'NVCC': sys.executable, 'MYGEMM_CUTLASS_ROOT': str(root), 'MYGEMM_TUNE_RESULTS_DIR': str(root / 'results')}
            args = ['latest_tuning.py', '--shape','1','4096','4096', '--shape','1','5120','4096', '--rounds','1','--search-rounds','1','--iterations','1']
            with patch.dict(os.environ, env), patch.object(sys, 'argv', args), patch.object(latest_tuning, 'PROJECT', root), \
                 patch.object(latest_tuning.subprocess, 'check_output', side_effect=lambda cmd, input, text: ''.join(x+'\n' for x in sorted(set(input.splitlines())))), \
                 patch.object(latest_tuning.subprocess, 'run', run), contextlib.redirect_stdout(io.StringIO()):
                latest_tuning.main()
            self.assertEqual(calls[:-1], [(nk, phase) for nk in ('n4096.k4096', 'n5120.k4096') for phase in ('base','stage_1','stage_2','stage_3','stage_4','stage_5','final')])
            self.assertEqual(calls[-1][1], 'winners')

    def test_warp_workspace_shape_filter(self):
        from latest_tuning import WarpConfig, warp_supports
        c = WarpConfig(32, 128, 16, 16, split=16)
        self.assertTrue(warp_supports(c, (32, 12800, 5120)))
        self.assertFalse(warp_supports(c, (8192, 12800, 5120)))
        self.assertTrue(warp_supports(c._replace(split=1), (8192, 12800, 5120)))

    def test_warp_space_and_family_retention(self):
        from latest_tuning import WarpConfig, warp_candidates, family
        base = warp_candidates(0, 4096, ())
        self.assertGreater(len(base), 20)
        self.assertEqual(len(base), len({c.mode for c in base}))
        sliced = warp_candidates(1, 4096, base)
        self.assertIn(WarpConfig(8, 16, 8, 8, slices=8, slice_size=128), sliced)
        stage4 = warp_candidates(4, 4096, (WarpConfig(8, 16, 8, 8),))
        self.assertEqual({(c.grid, c.swizzle) for c in stage4}, {(0, 0), (0, 1), (1, 0), (1, 1)})
        stock = {WarpConfig(*c) for c in latest_tuning.warp_toolkit.stock_configs(4096)}
        self.assertTrue(stock.issubset(base))
        self.assertEqual({c for c in warp_candidates(2, 4096, tuple(stock)) if not c.dynamic}, stock)
        self.assertEqual(len(sliced), len({c.mode for c in sliced}))
        kept = retain({}, {**{c: 100. for c in base}, Config(64, 32): 1.}, 60)
        self.assertIn('warp_mma', {family(c) for c in kept})
        self.assertIn('wgmma', {family(c) for c in kept})
        improved = retain(kept, {base[0]: .5}, 1)
        self.assertEqual(improved[base[0]], .5)

    def test_each_stage_expands_the_expected_parameter(self):
        base = set(gen_gemm_func(0, ()))
        self.assertEqual({(c.tile_m, c.tile_n) for c in base}, {(64, 32), (64, 64), (64, 128), (128, 128)})
        candidates = {Config(128, 128)}
        self.assertEqual({c.tile_k for c in gen_gemm_func(1, candidates)}, {128, 256})
        self.assertEqual({c.stages for c in gen_gemm_func(2, candidates)}, {3, 4, 5, 6})
        self.assertEqual({c.tma_store for c in gen_gemm_func(3, candidates)}, {0, 1})
        candidates = {Config(128, 128, tma_store=1)}
        scheduled = set(gen_gemm_func(4, candidates))
        self.assertEqual({c.m_group for c in scheduled}, {0, 8, 16})
        self.assertEqual({c.persistent for c in scheduled}, {0, 1, 2, 3, 4})
        pingpong = {c for c in scheduled if c.persistent}
        self.assertEqual(len({c for c in pingpong if c.cluster_m == 2}), 64)
        self.assertEqual(len({c for c in pingpong if c.cluster_m == 4}), 64)
        self.assertEqual(len({c for c in pingpong if c.cluster_m == 8}), 64)
        cluster8 = {c for c in scheduled if c.cluster_m == 8}
        self.assertEqual({c.tile_n for c in cluster8}, {128})
        self.assertTrue(all(c.persistent for c in cluster8))
        self.assertEqual({c.tile_m for c in pingpong}, {64, 128})
        self.assertEqual({(c.tile_m, c.tile_k, c.stages, c.persistent) for c in pingpong},
                         set(product((64, 128), (128, 256), (3, 4, 5, 6), (1, 2, 3, 4))))
        self.assertEqual(len({c.mode for c in scheduled}), len(scheduled))
        self.assertEqual(Config(128, 128, stages=6, tma_store=1, persistent=1, cluster_m=2).mode, 9139)
        self.assertEqual(Config(128, 128, stages=6, tma_store=1, persistent=1, cluster_m=4).mode,
                         8_009_139)
        self.assertEqual(Config(128, 128, stages=6, tma_store=1, persistent=1, cluster_m=8).mode,
                         9_009_139)
        a = Config(128, 128, stages=6, tma_store=1, persistent=1)
        self.assertEqual(len({a._replace(persistent=i).mode for i in (1, 2, 3, 4)}), 4)
        self.assertEqual([Config(128, 128, stages=6, tma_store=1, persistent=i).mode
                          for i in (1, 2, 3, 4)], [9139, 69139, 129139, 189139])
        tile64 = Config(64, 128, stages=6, tma_store=1, persistent=1)
        self.assertNotEqual(tile64.mode, a.mode)
        epilogues = set(gen_gemm_func(5, (a,)))
        self.assertEqual(len(epilogues), 6)
        self.assertEqual({(c.a_scale_policy, c.output_stages) for c in epilogues},
                         set(product((0, 1, 2), (1, 2))))
        self.assertEqual(len({c.mode for c in epilogues}), 6)
        self.assertIn(a, epilogues)

    def test_shared_limit_and_cluster_tails(self):
        shape = (8192, 4096, 4096)
        self.assertFalse(supports(Config(128, 128, tile_k=256, stages=4), shape))
        pingpong = Config(128, 128, stages=6, tma_store=1, persistent=1)
        self.assertTrue(supports(pingpong, shape))
        self.assertFalse(supports(pingpong, (1, 4096, 4096)))
        tile64 = Config(64, 128, stages=6, tma_store=1, persistent=1)
        self.assertTrue(supports(tile64, (1024, 5120, 2048)))
        self.assertFalse(supports(tile64, (1, 5120, 2048)))
        self.assertFalse(supports(tile64, (65, 5120, 2048)))

    def test_clustered_modes_and_shape_filters(self):
        cluster2 = Config(128, 128, stages=6, tma_store=1, persistent=2)
        cluster4 = cluster2._replace(cluster_m=4)
        cluster8 = cluster2._replace(cluster_m=8)
        self.assertNotEqual(cluster2.mode, cluster4.mode)
        self.assertNotEqual(cluster4.mode, cluster8.mode)
        self.assertTrue(supports(cluster4, (1024, 4096, 4096)))
        self.assertTrue(supports(cluster8, (1024, 4096, 4096)))
        self.assertFalse(supports(cluster4, (384, 4096, 4096)))
        self.assertFalse(supports(cluster8, (896, 4096, 4096)))
        self.assertFalse(supports(cluster4, (512, 128, 4096)))
        self.assertFalse(supports(cluster4._replace(persistent=0), (1024, 4096, 4096)))
        self.assertFalse(supports(cluster8._replace(persistent=0), (1024, 4096, 4096)))
        self.assertFalse(supports(cluster8._replace(tile_n=64), (1024, 4096, 4096)))

    def test_cluster_pair_capacity_matches_cta_grid_cap(self):
        for cluster_m, expected in ((2, (24, 12, 24)), (4, (12, 6, 24))):
            counts = clustered_launch_counts(8, 6, cluster_m, 2)
            self.assertEqual(counts, expected)
            jobs, pairs, cta_cap = counts
            self.assertEqual(pairs * cluster_m, cta_cap)
            self.assertEqual(jobs % 2, 0)
        self.assertEqual(clustered_launch_counts(4, 1, 4, 2), (1, 0, 2))
        self.assertEqual(clustered_launch_counts(16, 6, 8, 2), (12, 6, 48))

    def test_same_nk_uses_union_of_surviving_configurations(self):
        shapes = [(1, 4096, 4096), (8, 4096, 4096), (1, 5120, 4096)]
        first, second = Config(64, 32), Config(64, 64)
        retained = {shapes[0]: {first: 1.0}, shapes[1]: {second: 2.0}, shapes[2]: {second: 3.0}}
        plan = make_plan(1, shapes, retained)
        self.assertEqual(plan[shapes[0]], plan[shapes[1]])
        self.assertEqual({c.tile_n for c in plan[shapes[0]] if isinstance(c, Config)}, {32, 64})
        self.assertEqual({c.tile_n for c in plan[shapes[2]] if isinstance(c, Config)}, {64})

    def test_parent_file_is_sort_u_and_separated_by_nk(self):
        a, b = Config(64, 32), Config(64, 64)
        retained = {(1,4096,4096): {a: 1, b: 2}, (2,4096,4096): {a: 3},
                    (1,5120,4096): {a: 4}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'parents.txt'
            make_plan(1, list(retained), retained, path)
            lines = path.read_text().splitlines()
        self.assertEqual(lines, sorted(set(lines)))
        self.assertEqual(len(lines), 3)

    def test_stage_cap_and_merged_cap_with_deduplication(self):
        self.assertEqual(STAGE_TOPK, (60, 30, 30, 10, 10, 10))
        shapes = [(8192, 4096, 4096)]
        space = set(gen_gemm_func(0, ()))
        for stage in range(1, len(STAGE_TOPK)):
            space = {c for c in make_plan(stage, shapes, {shapes[0]: dict.fromkeys(space, 0)})[shapes[0]] if isinstance(c, Config)}
        self.assertEqual(len({c.mode for c in space}), len(space))
        configs = sorted(Config(128, 128, *values) for values in product(
            (128, 256), (3, 4, 5, 6), (0, 1), (0, 8, 16), (0, 1)))
        previous = {config: 10 + i for i, config in enumerate(configs[:60])}
        winner = configs[0]
        measured = {config: 1 + i / 100 for i, config in enumerate(configs[::-1])}
        measured[winner] = 0.5
        merged = retain(previous, measured, STAGE_TOPK[4])
        self.assertEqual(len(merged), 60)
        self.assertEqual(merged[winner], 0.5)
        self.assertEqual(sum(config not in previous for config in merged), 9)


if __name__ == "__main__":
    unittest.main()
