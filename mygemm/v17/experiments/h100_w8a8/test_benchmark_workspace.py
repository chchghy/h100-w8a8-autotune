import ast
from pathlib import Path
import unittest
from unittest.mock import Mock

from bench_full_ab import allocate_workspace


class WorkspaceTest(unittest.TestCase):
    def test_many_candidates_allocate_one_maximum_buffer(self):
        torch = Mock()
        candidates = {str(i): (i, 'warp_mma', str(i), (i % 16 + 1) * 24 * 1024**2)
                      for i in range(1100)}
        buffer = allocate_workspace(torch, candidates, 'cuda')
        torch.empty.assert_called_once_with(384 * 1024**2, dtype=torch.uint8, device='cuda')
        self.assertIs(buffer, torch.empty.return_value)
        self.assertTrue(all(len(spec) == 4 for spec in candidates.values()))

    def test_zero_workspace_has_valid_pointer_storage(self):
        torch = Mock()
        allocate_workspace(torch, {'native': (1000, 'wgmma', '', 0)}, 'cuda')
        torch.empty.assert_called_once_with(128, dtype=torch.uint8, device='cuda')

    def test_candidate_metadata_loop_cannot_allocate_workspace(self):
        source = Path(__file__).with_name('bench_full_ab.py').read_text()
        tree = ast.parse(source)
        loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)
                 and isinstance(node.iter, ast.Name) and node.iter.id == 'candidate_specs']
        self.assertTrue(loops)
        for loop in loops:
            for node in ast.walk(loop):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(ast.unparse(node.func), 'torch.empty')


if __name__ == '__main__':
    unittest.main()
