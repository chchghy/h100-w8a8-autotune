from pathlib import Path
import unittest


HERE = Path(__file__).resolve().parent


class ClusterFullBMulticastSourceTest(unittest.TestCase):
    def test_flag_reaches_both_stage_and_final_builds(self):
        cmake = (HERE / "CMakeLists.txt").read_text()
        tuner = (HERE / "latest_tuning.py").read_text()
        self.assertIn("MYGEMM_PINGPONG_CLUSTER_FULL_B_MULTICAST", cmake)
        self.assertEqual(tuner.count("-DMYGEMM_PINGPONG_CLUSTER_FULL_B_MULTICAST=ON"), 2)

    def test_clusters4_8_and16_use_full_b_descriptor_and_multicast(self):
        device = (HERE / "native_sm90_pingpong_device.cuh").read_text()
        launcher = (HERE / "native_sm90_int8.cu").read_text()
        self.assertIn("kClusterFullBMulticast && ClusterM >= 4", device)
        self.assertIn("if (rank == 0)", device)
        self.assertIn("&sB(0, k, stage)", device)
        self.assertIn("kClusterFullBMulticast && ClusterM >= 4", launcher)
        self.assertIn("? TileN", launcher)
        self.assertIn('"_cluster4_pingpong_full_b_multicast"', launcher)
        self.assertIn('"_cluster8_pingpong_full_b_multicast"', launcher)
        self.assertIn('"_cluster16_pingpong_full_b_multicast"', launcher)
        self.assertIn("#undef MYGEMM_LATEST_CLUSTER_SUFFIX_16", launcher)
        self.assertIn("#undef MYGEMM_LATEST_CLUSTER16_SUFFIX_1", launcher)
        self.assertIn("static_assert(!Clustered || ClusterM == 2 || ClusterM == 4 || ClusterM == 8 || ClusterM == 16);", device)
        self.assertIn("constexpr int kTileN = 128;", device)
        self.assertIn("int TileN = kTileN>", device)
        self.assertIn("int TileN = native_sm90_pingpong_detail::kTileN>", launcher)
        self.assertIn("static_assert(TileN == 128 || TileN == 256);", device)
        self.assertIn("static_assert(TileN == 32 || TileN == 64 || TileN == 128 || TileN == 256);", launcher)
        self.assertIn("static_assert(ClusterM < 8 || TileN == 128 || (TileN == 256 && TileM == 64));", launcher)
        self.assertIn("float2 scale_b_registers[TileN / kNHalf][8];", device)
        self.assertIn("for (int half = 0; half < TileN / kNHalf; ++half)", device)
        self.assertIn("for (int n_half = 0; n_half < TileN / kNHalf; ++n_half)", device)
        self.assertIn("n_start + n_half * kNHalf", device)

    def test_cluster8_and16_candidates_are_persistent_and_full_width(self):
        import sys
        sys.path.insert(0, str(HERE))
        from latest_tuning import Config, persistent_cluster_candidates
        tuning = (HERE / "latest_tuning.py").read_text()
        self.assertIn("if cluster_m >= 8 and tn != 128:", tuning)
        self.assertIn("if tn != 256 or cluster_m == 16:", tuning)
        self.assertIn("for stages, persistent in product((4, 5), (1, 2, 3, 4)):", tuning)
        self.assertIn("for cluster_m in (2, 4, 8, 16):", tuning)
        self.assertIn("yield Config(64, 256, tile_k=128, stages=stages, tma_store=1,", tuning)
        self.assertIn("if tn == 256 and (not persistent or tm != 64 or tk != 128", tuning)
        self.assertIn("if cluster_m not in (2, 4, 8, 16) or (not persistent and cluster_m != 2):", tuning)
        seed = Config(64, 128, stages=4, tma_store=1, persistent=1)
        clusters = {c.cluster_m for c in persistent_cluster_candidates((seed,))}
        self.assertEqual(clusters, {2, 4, 8, 16})
        launcher = (HERE / "native_sm90_int8.cu").read_text()
        self.assertIn("if constexpr (ClusterM >= 8 && Persistent == 0)", launcher)

    def test_cluster16_has_nonportable_opt_in_and_cluster_occupancy(self):
        launcher = (HERE / "native_sm90_int8.cu").read_text()
        self.assertIn("cudaFuncAttributeNonPortableClusterSizeAllowed", launcher)
        self.assertIn("cudaOccupancyMaxActiveClusters", launcher)
        self.assertIn("if constexpr (ClusterM == 16)", launcher)
        self.assertIn("if (cluster_size == 16)", launcher)
        self.assertIn("status = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);", launcher)
        launch_path = launcher[launcher.index("void launch_fused_pingpong_impl"):launcher.index("template <bool Raster = false", launcher.index("void launch_fused_pingpong_impl"))]
        self.assertLess(launch_path.index("cudaFuncAttributeNonPortableClusterSizeAllowed"),
                        launch_path.index("cudaOccupancyMaxActiveClusters"))
        self.assertLess(launch_path.index("cudaOccupancyMaxActiveClusters"), launch_path.index("cudaLaunchKernelEx"))
        resources_path = launcher[launcher.index("bool fused_tune_kernel_resources_fit"):launcher.index("template <int TileM, int TileN, int TileK", launcher.index("bool fused_tune_kernel_resources_fit"))]
        self.assertLess(resources_path.index("cudaFuncAttributeNonPortableClusterSizeAllowed"),
                        resources_path.index("cudaOccupancyMaxActiveClusters"))
        self.assertIn("MYGEMM_LATEST_LAUNCH_SELECT(persistent)(mode, tile_m, tile_n, tile_k, stages, tma_store, m_group, persistent, a_scale_policy, output_stages, cluster_m)", launcher)
        self.assertIn("launch_fused_pingpong<false, 4, stages, tile_m, a_scale_policy, output_stages, tile_k, cluster_m, tile_n>", launcher)

    def test_cluster16_candidate_support_requires_persistent_tile128_and_alignment(self):
        tuning = (HERE / "latest_tuning.py").read_text()
        launcher = (HERE / "native_sm90_int8.cu").read_text()
        self.assertIn("cluster_m not in (2, 4, 8, 16)", tuning)
        self.assertIn("if cluster_m >= 8 and tn != 128:", tuning)
        self.assertIn("if constexpr (ClusterM >= 8 && Persistent == 0)", launcher)
        self.assertIn("if constexpr (ClusterM == 16 && TileN != 128)", launcher)
        self.assertIn("m_tiles % ClusterM == 0", launcher)
        self.assertIn("consumer_jobs % native_sm90_pingpong_detail::kConsumerGroups == 0", launcher)

    def test_transpose_runtime_limits_match_tuner_boundaries(self):
        bridge = (HERE / "latest_bridge.cpp").read_text()
        launcher = (HERE / "native_sm90_int8.cu").read_text()
        self.assertIn("m < 1 || m > 128", bridge)
        self.assertIn("if (variant >= 10 && m > 16)", bridge)
        self.assertIn("tile_n == 8 ? 16 : 128", launcher)
        self.assertIn("mygemm_smallm_wgmma_transpose_run", launcher)

    def test_cluster16_search_script_is_narrow_and_fresh(self):
        script = (HERE / "autotune_cluster16_targets.sh").read_text()
        for shape in ((2048, 5120, 2048), (4096, 4096, 12288),
                      (8192, 24576, 4096), (8192, 25600, 5120)):
            self.assertIn("--shape " + " ".join(map(str, shape)), script)
        self.assertIn("--rounds 10 --search-rounds 3 --iterations 20", script)
        self.assertIn("cluster16-targets-", script)


if __name__ == "__main__":
    unittest.main()
