import unittest

class ScheduleCoverage(unittest.TestCase):
    def test_raster_and_default_cover_pairs_once(self):
        for total_pairs in range(1, 128):
            for stride in range(1, min(67, total_pairs + 1)):
                for raster in (False, True):
                    seen=[]
                    for slot in range(stride):
                        for pair in range(slot, total_pairs, stride):
                            wave = pair - slot
                            for wg in range(2):
                                if raster and total_pairs - wave >= stride:
                                    job=2*wave+slot+wg*stride
                                else:
                                    job=2*pair+wg
                                seen.append(job)
                    self.assertEqual(sorted(seen), list(range(total_pairs*2)), (total_pairs,stride,raster))
if __name__ == '__main__': unittest.main()
