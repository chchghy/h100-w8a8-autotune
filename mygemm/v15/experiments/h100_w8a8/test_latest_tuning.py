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
from latest_tuning import (Config, SmallMTransposeConfig, UnifiedConfig, STAGE_TOPK, family, gen_gemm_func,
                           clustered_launch_counts, make_plan, retain, smallm_transpose_candidates, supports)
from bench_full_ab import planned_route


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
        self.assertEqual(len({c for c in pingpong if c.cluster_m == 2}), 72)
        self.assertEqual(len({c for c in pingpong if c.cluster_m == 4}), 72)
        self.assertEqual(len({c for c in pingpong if c.cluster_m == 8}), 72)
        self.assertEqual(len({c for c in pingpong if c.cluster_m == 16}), 64)
        cluster8 = {c for c in scheduled if c.cluster_m == 8}
        cluster16 = {c for c in scheduled if c.cluster_m == 16}
        self.assertEqual({c.tile_n for c in cluster8}, {128, 256})
        self.assertTrue(all(c.persistent for c in cluster8))
        self.assertEqual({c.tile_n for c in cluster16}, {128})
        self.assertTrue(all(c.persistent for c in cluster16))
        self.assertEqual({c.tile_m for c in pingpong}, {64, 128})
        self.assertEqual({(c.tile_m, c.tile_k, c.stages, c.persistent) for c in pingpong},
                         set(product((64, 128), (128, 256), (3, 4, 5, 6), (1, 2, 3, 4))))
        self.assertEqual(len({c.mode for c in scheduled}), len(scheduled))
        self.assertEqual(Config(128, 128, stages=6, tma_store=1, persistent=1, cluster_m=2).mode, 9139)
        self.assertEqual(Config(128, 128, stages=6, tma_store=1, persistent=1, cluster_m=4).mode,
                         8_009_139)
        self.assertEqual(Config(128, 128, stages=6, tma_store=1, persistent=1, cluster_m=8).mode,
                         9_009_139)
        self.assertEqual(Config(128, 128, stages=6, tma_store=1, persistent=1, cluster_m=16).mode,
                         11_009_139)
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

    def test_nonpersistent_wgmma_accepts_legacy_tile_n_candidates(self):
        shape = (1024, 4096, 4096)
        for tile_n in (32, 64):
            candidate = Config(64, tile_n)
            self.assertEqual(family(candidate), "wgmma")
            self.assertTrue(supports(candidate, shape), candidate)

    def test_tile_n256_is_added_as_a_stable_persistent_candidate_family(self):
        candidates = set(gen_gemm_func(4, ()))
        wide = {c for c in candidates if c.tile_n == 256}
        expected = {
            Config(64, 256, tile_k=128, stages=stages, tma_store=1,
                   persistent=persistent, cluster_m=cluster)
            for stages in (4, 5)
            for persistent in (1, 2, 3, 4)
            for cluster in (2, 4, 8)
        }
        self.assertEqual(wide, expected)
        self.assertEqual(len({c.mode for c in candidates}), len(candidates))
        self.assertEqual(Config(128, 128, stages=6, tma_store=1, persistent=1).mode, 9139)
        for candidate in wide:
            self.assertTrue(supports(candidate, (8192, 24576, 4096)), candidate)
        scale_variants = set(gen_gemm_func(5, wide))
        self.assertEqual(len(scale_variants), len(wide) * 6)
        self.assertEqual(len({c.mode for c in scale_variants}), len(scale_variants))
        self.assertTrue(all(supports(c, (8192, 24576, 4096)) for c in scale_variants))
        self.assertEqual({c.a_scale_policy for c in scale_variants}, {0, 1, 2})
        self.assertFalse(supports(Config(64, 256, tile_k=128, stages=4, tma_store=1,
                                         persistent=1), (128, 5120, 4096)))
        self.assertFalse(supports(Config(64, 256, tile_k=256, stages=4, tma_store=1,
                                         persistent=1), (8192, 24576, 4096)))
        self.assertFalse(supports(Config(64, 256, tile_k=128, stages=3, tma_store=1,
                                         persistent=1), (8192, 24576, 4096)))
        self.assertFalse(supports(Config(64, 256, tile_k=128, stages=4, tma_store=1,
                                         persistent=0), (8192, 24576, 4096)))
        self.assertFalse(supports(Config(128, 256, tile_k=128, stages=4, tma_store=1,
                                         persistent=1), (8192, 24576, 4096)))
        self.assertFalse(supports(Config(64, 256, tile_k=128, stages=4, tma_store=1,
                                         persistent=1, cluster_m=16), (8192, 24576, 4096)))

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
        cluster16 = cluster2._replace(cluster_m=16)
        self.assertNotEqual(cluster2.mode, cluster4.mode)
        self.assertNotEqual(cluster4.mode, cluster8.mode)
        self.assertNotEqual(cluster8.mode, cluster16.mode)
        self.assertTrue(supports(cluster4, (1024, 4096, 4096)))
        self.assertTrue(supports(cluster8, (1024, 4096, 4096)))
        self.assertFalse(supports(cluster4, (384, 4096, 4096)))
        self.assertFalse(supports(cluster8, (896, 4096, 4096)))
        self.assertFalse(supports(cluster4, (512, 128, 4096)))
        self.assertFalse(supports(cluster4._replace(persistent=0), (1024, 4096, 4096)))
        self.assertFalse(supports(cluster8._replace(persistent=0), (1024, 4096, 4096)))
        self.assertFalse(supports(cluster8._replace(tile_n=64), (1024, 4096, 4096)))
        self.assertFalse(supports(cluster16._replace(persistent=0), (1024, 4096, 4096)))
        self.assertFalse(supports(cluster16._replace(tile_n=64), (1024, 4096, 4096)))
        self.assertFalse(supports(cluster16, (2049, 5120, 2048)))

    def test_cluster16_candidates_support_the_four_target_shapes(self):
        target_shapes = ((2048, 5120, 2048), (4096, 4096, 12288),
                         (8192, 24576, 4096), (8192, 25600, 5120))
        for tile_m in (64, 128):
            candidate = Config(tile_m, 128, tile_k=128, stages=3, tma_store=1,
                               persistent=1, cluster_m=16)
            for shape in target_shapes:
                self.assertTrue(supports(candidate, shape), (tile_m, shape))
            self.assertFalse(supports(candidate, (2049, 5120, 2048)))
            self.assertFalse(supports(candidate._replace(persistent=0), target_shapes[0]))
        cluster16_modes = {c.mode for c in gen_gemm_func(4, ()) if c.cluster_m == 16}
        self.assertEqual(len(cluster16_modes), 64)
        self.assertTrue(cluster16_modes.isdisjoint(range(10_000_000, 10_000_020)))
        self.assertTrue(cluster16_modes.isdisjoint(range(20_000_000, 20_000_020)))

    def test_planned_route_uses_config_name_for_high_modes(self):
        self.assertEqual(planned_route("native_sm90_fused_tune_128x128x128_pipeline6_cluster16_pingpong_full_b_multicast", 11_009_139),
                         "wgmma")
        self.assertEqual(planned_route("wgmma_transpose_Ct_BAt_Tile64x8x128", 20_000_000),
                         "smallm_wgmma_transpose")
        self.assertEqual(planned_route("warp_mma_8_16_8_8", 1_000_000), "warp_mma")
        self.assertEqual(planned_route("native_sm90_unified_64x128x128_pipeline4_tma_store", 30_000_000),
                         "wgmma")

    def test_unified_candidate_mode_namespace_and_empty_config(self):
        unified = UnifiedConfig()
        self.assertEqual(unified._asdict(), {})
        self.assertEqual(tuple(unified), ())
        self.assertEqual(unified.tile_m, 64)
        self.assertEqual(family(unified), "wgmma")
        self.assertNotIn(unified.mode, range(10_000_000, 10_000_010))
        self.assertNotIn(unified.mode, range(20_000_000, 20_000_010))
        self.assertGreater(unified.mode, 11_000_000)
        cluster16_modes = {c.mode for c in gen_gemm_func(4, ()) if isinstance(c, Config) and c.cluster_m == 16}
        self.assertNotIn(unified.mode, cluster16_modes)

    def test_unified_candidate_supports_five_targets_and_rejects_boundaries(self):
        unified = UnifiedConfig()
        targets = ((128, 5120, 4096), (128, 5120, 5120), (128, 5120, 6400),
                   (128, 5120, 12800), (128, 24576, 4096))
        self.assertTrue(all(supports(unified, shape) for shape in targets))
        self.assertFalse(supports(unified, (127, 5120, 4096)))
        self.assertFalse(supports(unified, (128, 5121, 4096)))
        self.assertFalse(supports(unified, (128, 5120, 4097)))
        self.assertFalse(supports(unified, (128, 8_388_608, 4096)))
        self.assertFalse(supports(unified, (128, 5120, 131072)))
        # M=128 uses the existing Small64 route below N=5120 and Wide at/above it.
        self.assertTrue(supports(unified, (128, 4096, 4096)))

    def test_unified_candidate_is_preserved_by_all_later_stages(self):
        unified = UnifiedConfig()
        for stage in range(1, len(STAGE_TOPK)):
            generated = tuple(gen_gemm_func(stage, (unified,)))
            self.assertEqual(generated.count(unified), 1)
            if stage != 4:
                self.assertEqual(set(generated), {unified})
        shape = (128, 5120, 4096)
        plan = make_plan(1, [shape], {shape: {unified: 1.0}})
        self.assertEqual([c for c in plan[shape] if family(c) == "wgmma"], [unified])

    def test_generated_include_excludes_unified_dispatch(self):
        from latest_tuning import build_stage
        unified = UnifiedConfig()
        config = Config(64, 128)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            library = work / "cmake/libmygemm_latest.so"
            shape = (128, 5120, 4096)
            plan = {shape: [unified, config]}
            with patch.object(latest_tuning.subprocess, "run", return_value=None):
                build_stage(plan, "unified_test", library, work)
            generated = (work / "unified_test.inc").read_text()
            stage_plan = json.loads((work / "unified_test.json").read_text())
        self.assertIn(f"MYGEMM_LATEST_CANDIDATE({config.mode},", generated)
        self.assertNotIn(str(unified.mode), generated)
        self.assertIn(unified.mode, stage_plan["128,5120,4096"])

    def test_unified_bridge_dispatch_calls_existing_native_api(self):
        source = (Path(__file__).with_name("latest_bridge.cpp")).read_text()
        self.assertIn("constexpr int kUnifiedMode = 30'000'000", source)
        self.assertIn("native::native_sm90_unified_config(m, n, k) != nullptr", source)
        self.assertIn("native::native_sm90_unified_run(m, n, k", source)
        self.assertIn("if (unified_mode(mode))", source)

    def test_cluster2_b_multicast_is_limited_to_unified_m128_wide_path(self):
        source = (Path(__file__).with_name("native_sm90_int8.cu")).read_text()
        self.assertIn("UnifiedPath select_unified_path(int m, int n, int k, bool use_cluster2 = false)", source)
        self.assertIn("return use_cluster2 && m == 128 ? UnifiedPath::WideCluster2 : UnifiedPath::Wide;", source)
        self.assertIn("launch_tma_impl<64, 128, 4, true, true, true, true, 128, 0, false, true>", source)
        self.assertEqual(source.count("select_unified_path(m, n, k, true)"), 2)
        self.assertIn("select_unified_path(m, n, k);", source)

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
