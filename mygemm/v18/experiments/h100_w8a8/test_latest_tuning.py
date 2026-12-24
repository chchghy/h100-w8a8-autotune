import unittest
from pathlib import Path

from latest_tuning import (
    Config,
    RETAIN,
    SplitK2Config,
    SmallMTransposeConfig,
    STAGE_SCHEDULE,
    UnifiedConfig,
    WarpConfig,
    family,
    make_plan,
    persistent_cluster_candidates,
    persistent_seed_candidates,
    retain,
    supports,
)
from bench_full_ab import planned_route


class V21TuningPlanTest(unittest.TestCase):
    def test_human_readable_stage_order(self):
        stages = [(family_name, label) for family_name, label, _, _ in STAGE_SCHEDULE]
        self.assertEqual(stages[:4], [
            ("warp_mma", "base"), ("wgmma", "base"),
            ("wgmma_fixed", "fixed_path"), ("smallm_transpose", "exhaustive")])
        self.assertEqual([label for family_name, label in stages if family_name == "warp_mma"],
                         ["base", "k_slice", "k_split", "grid_layout", "n_swizzle"])
        self.assertEqual([label for family_name, label in stages if family_name == "wgmma"],
                         ["base", "tile_k", "pipeline_depth", "tma_store", "m_group"])
        self.assertEqual([label for family_name, label in stages if family_name == "persistent_wgmma"],
                         ["seed", "cluster_m", "scale_output"])
        self.assertEqual(STAGE_SCHEDULE[-1][:3], ("wgmma_splitk", "split_k2", "split_k2"))
        self.assertEqual(RETAIN, 30)
        self.assertEqual([topk for family_name, _, _, topk in STAGE_SCHEDULE if family_name == "warp_mma"],
                         [30, 20, 20, 8, 8])
        self.assertEqual([topk for family_name, _, _, topk in STAGE_SCHEDULE if family_name == "wgmma"],
                         [8, 8, 8, 8, 6])
        self.assertEqual([topk for family_name, _, _, topk in STAGE_SCHEDULE if family_name == "persistent_wgmma"],
                         [6, 6, 6])

    def test_family_stages_do_not_mix_parent_pools(self):
        shape = (64, 5120, 6400)
        warp = WarpConfig(8, 16, 8, 8)
        wgmma = Config(64, 64)
        retained = {shape: {warp: 10.0, wgmma: 11.0}}
        warp_plan = make_plan("warp_mma", 1, [shape], retained)[shape]
        wgmma_plan = make_plan("wgmma", 1, [shape], retained)[shape]
        self.assertTrue(warp_plan)
        self.assertTrue(wgmma_plan)
        self.assertTrue(all(family(candidate) == "warp_mma" for candidate in warp_plan))
        self.assertTrue(all(family(candidate) == "wgmma" for candidate in wgmma_plan))
        self.assertTrue(all(candidate.tile_k in (128, 256) for candidate in wgmma_plan))

    def test_same_nk_parents_are_union_deduplicated_across_m(self):
        shapes = [(32, 5120, 6400), (64, 5120, 6400)]
        a, b = Config(64, 64), Config(64, 128)
        retained = {shapes[0]: {a: 10.0, b: 11.0}, shapes[1]: {b: 9.0}}
        plans = [make_plan("wgmma", 1, shapes, retained)[shape] for shape in shapes]
        self.assertEqual({candidate.mode for candidate in plans[0]}, {candidate.mode for candidate in plans[1]})
        self.assertEqual(len(plans[0]), len({candidate.mode for candidate in plans[0]}))
        self.assertEqual({candidate.tile_n for candidate in plans[0]}, {64, 128})

    def test_cross_stage_merge_preserves_previous_candidates_per_family(self):
        warp = WarpConfig(8, 16, 8, 8)
        old = Config(64, 64)
        new = Config(64, 128)
        previous = {warp: 30.0, old: 20.0}
        merged = retain(previous, {old: (25.0, {}), new: (10.0, {})}, stage_topk=1, m=64)
        self.assertEqual(merged[old], 25.0)
        self.assertEqual(merged[new], 10.0)
        self.assertEqual(merged[warp], 30.0)

    def test_persistent_seeds_expand_cluster_m_separately(self):
        seed_parent = Config(64, 128, stages=4, tma_store=1)
        seeds = set(persistent_seed_candidates((seed_parent,), (1024, 5120, 4096)))
        self.assertTrue(seeds)
        self.assertEqual({candidate.persistent for candidate in seeds}, {1, 2, 3, 4})
        self.assertEqual({candidate.cluster_m for candidate in seeds}, {2})
        expanded = set(persistent_cluster_candidates(seeds))
        self.assertEqual({candidate.cluster_m for candidate in expanded}, {2, 4, 8, 16})
        self.assertTrue(all(candidate.persistent for candidate in expanded))

    def test_persistent_rejects_tile_n_unsupported_by_pingpong_storage(self):
        shape = (1024, 5120, 4096)
        unsupported_parent = Config(64, 64, stages=4, tma_store=1)
        generated = tuple(persistent_seed_candidates((unsupported_parent,), shape))
        self.assertTrue(generated)
        self.assertTrue(all(candidate.tile_n != 64 for candidate in generated))
        unsupported = unsupported_parent._replace(persistent=1)
        self.assertFalse(supports(unsupported, shape))

    def test_splitk2_is_shape_limited(self):
        candidate = SplitK2Config()
        self.assertTrue(supports(candidate, (64, 5120, 12800)))
        self.assertTrue(supports(candidate, (128, 5120, 12800)))
        self.assertFalse(supports(candidate, (32, 5120, 12800)))
        self.assertFalse(supports(candidate, (64, 5120, 6400)))
        self.assertEqual(candidate.mode, 40_000_000)
        self.assertEqual(planned_route("wgmma_splitk2_Tile64x64x256", candidate.mode), "wgmma_split_k2")

    def test_splitk2_and_fixed_path_remain_distinct_retained_keys(self):
        splitk2 = SplitK2Config()
        fixed = UnifiedConfig()
        transpose = SmallMTransposeConfig(0)
        self.assertNotEqual(splitk2, fixed)
        self.assertNotEqual(splitk2, transpose)
        retained = retain({fixed: 20.0, transpose: 15.0}, {splitk2: (10.0, {})}, 1, 128)
        self.assertEqual({family(config) for config in retained},
                         {"wgmma_fixed", "smallm_transpose", "wgmma_splitk"})

    def test_splitk2_bridge_covers_support_info_workspace_and_launch(self):
        source = Path(__file__).with_name("latest_bridge.cpp").read_text()
        self.assertIn("splitk2_supports(mode, m, n, k)", source)
        self.assertIn("mygemm_wgmma_splitk2_run(m, n, k, workspace", source)
        self.assertIn("static_cast<size_t>(2) * m * n * sizeof(int32_t)", source)
        self.assertIn("wgmma_splitk2_Tile64x64x256", source)



    def test_select_final_candidates_preserves_cluster_diversity(self):
        from latest_tuning import select_final_candidates
        c8_a0 = Config(128, 128, 128, 6, 1, 0, 2, 0, 1, 8)
        c8_a1 = Config(128, 128, 128, 6, 1, 0, 2, 1, 1, 8)
        c8_a2 = Config(128, 128, 128, 6, 1, 0, 2, 2, 1, 8)
        c4_r = Config(128, 128, 128, 6, 1, 0, 2, 0, 1, 4)
        c2_r = Config(128, 128, 128, 6, 1, 0, 2, 0, 1, 2)
        c2_nr = Config(128, 128, 128, 6, 1, 0, 1, 0, 1, 2)
        retained = {c8_a0: 700.0, c8_a1: 710.0, c8_a2: 720.0, c4_r: 740.0, c2_r: 750.0, c2_nr: 760.0}
        chosen = select_final_candidates(retained)
        # a_scale_policy duplicates of c8 are collapsed, so c4 and c2 both make final!
        self.assertIn(c8_a0, chosen)
        self.assertNotIn(c8_a1, chosen)
        self.assertNotIn(c8_a2, chosen)
        self.assertIn(c4_r, chosen)
        self.assertIn(c2_r, chosen)
        self.assertIn(c2_nr, chosen)


if __name__ == "__main__":
    unittest.main()
