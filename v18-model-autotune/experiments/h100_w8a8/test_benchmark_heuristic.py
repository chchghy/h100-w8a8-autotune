import unittest
from bench_full_ab import MotherHeuristic


class HeuristicTest(unittest.TestCase):
    def test_small_m_warp_block_filter_and_family_independence(self):
        meta = {1: dict(family='warp_mma', mb=8), 2: dict(family='warp_mma', mb=16),
                3: dict(family='wgmma', mb=64), 4: dict(family='wgmma', mb=128)}
        h = MotherHeuristic(meta, 1)
        candidates = {str(i): (i, '', '', 0) for i in meta}
        self.assertEqual(set(h.select(1, candidates)), {'1', '3'})
        h.update(1, candidates, {'1': 10, '2': 20, '3': 5, '4': 10})
        self.assertEqual(h.state['warp_mma']['previous'], {1})
        self.assertEqual(h.state['wgmma']['previous'], {3})

    def test_previous_winner_and_never_accepted_blacklist(self):
        h = MotherHeuristic({1: dict(family='wgmma', mb=64),
                             2: dict(family='wgmma', mb=128)}, 1)
        candidates = {'a': (1, '', '', 0), 'b': (2, '', '', 0)}
        h.update(1, candidates, {'a': 3, 'b': 1})
        self.assertEqual(set(h.select(64, candidates)), {'b'})
        self.assertEqual(h.state['wgmma']['tests'][1], 1)

    def test_empty_family_is_explicit_failure(self):
        h = MotherHeuristic({1: dict(family='warp_mma', mb=8)}, 1)
        with self.assertRaisesRegex(RuntimeError, 'rejected all'):
            h.select(128, {'a': (1, '', '', 0)})

    def test_acceptance_ratio_and_topk(self):
        meta = {i: dict(family='wgmma', mb=64) for i in range(1, 4)}
        h = MotherHeuristic(meta, 3)
        candidates = {str(i): (i, '', '', 0) for i in meta}
        h.update(2048, candidates, {'1': 10, '2': 15, '3': 16})
        self.assertEqual(h.state['wgmma']['previous'], {1, 2})


if __name__ == '__main__':
    unittest.main()
