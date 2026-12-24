from pathlib import Path
import unittest


HERE = Path(__file__).resolve().parent


class ClusterFullBMulticastSourceTest(unittest.TestCase):
    def test_flag_reaches_both_stage_and_final_builds(self):
        cmake = (HERE / "CMakeLists.txt").read_text()
        tuner = (HERE / "latest_tuning.py").read_text()
        self.assertIn("MYGEMM_PINGPONG_CLUSTER_FULL_B_MULTICAST", cmake)
        self.assertEqual(tuner.count("-DMYGEMM_PINGPONG_CLUSTER_FULL_B_MULTICAST=ON"), 2)

    def test_clusters4_and8_use_full_b_descriptor_and_multicast(self):
        device = (HERE / "native_sm90_pingpong_device.cuh").read_text()
        launcher = (HERE / "native_sm90_int8.cu").read_text()
        self.assertIn("kClusterFullBMulticast && ClusterM >= 4", device)
        self.assertIn("if (rank == 0)", device)
        self.assertIn("&sB(0, k, stage)", device)
        self.assertIn("kClusterFullBMulticast && ClusterM >= 4", launcher)
        self.assertIn("? pp::kTileN", launcher)
        self.assertIn('"_cluster4_pingpong_full_b_multicast"', launcher)
        self.assertIn('"_cluster8_pingpong_full_b_multicast"', launcher)
        self.assertIn("static_assert(!Clustered || ClusterM == 2 || ClusterM == 4 || ClusterM == 8);", device)
        self.assertIn("static_assert(ClusterM != 8 || TileN == 128);", launcher)

    def test_cluster8_candidates_are_persistent_and_full_width(self):
        tuning = (HERE / "latest_tuning.py").read_text()
        self.assertIn("cluster_m=8", tuning)
        self.assertIn("if cluster_m == 8 and tn != 128:", tuning)
        self.assertIn("if cluster_m not in (2, 4, 8) or (not persistent and cluster_m != 2):", tuning)
        launcher = (HERE / "native_sm90_int8.cu").read_text()
        self.assertIn("if constexpr (ClusterM == 8 && Persistent == 0)", launcher)

    def test_transpose_runtime_limits_match_tuner_boundaries(self):
        bridge = (HERE / "latest_bridge.cpp").read_text()
        launcher = (HERE / "native_sm90_int8.cu").read_text()
        self.assertIn("m < 1 || m > 128", bridge)
        self.assertIn("if (variant >= 10 && m > 16)", bridge)
        self.assertIn("tile_n == 8 ? 16 : 128", launcher)
        self.assertIn("mygemm_smallm_wgmma_transpose_run", launcher)


if __name__ == "__main__":
    unittest.main()
