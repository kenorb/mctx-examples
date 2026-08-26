import os
import tempfile
import unittest

from mctx_seq.measure import RangeStats
from mctx_seq.search import run_search
from mctx_seq.viz import save_tree, tree_to_dot


def _small_search_result():
    stats = [
        RangeStats(start=1, end=100, zero_lines=10, seconds=0.01),
        RangeStats(start=101, end=200, zero_lines=19, seconds=0.01),
        RangeStats(start=201, end=300, zero_lines=19, seconds=0.01),
    ]
    return run_search(stats, num_simulations=32, seed=42), stats


class TestViz(unittest.TestCase):
    def test_tree_to_dot_structure(self):
        result, stats = _small_search_result()
        dot = tree_to_dot(result.tree, [s.label for s in stats])
        self.assertIn("digraph search_tree", dot)
        self.assertIn("root", dot)
        self.assertIn("seq 1 100", dot)
        self.assertIn("->", dot)
        self.assertTrue(dot.rstrip().endswith("}"))

    def test_tree_to_dot_max_nodes(self):
        result, stats = _small_search_result()
        dot = tree_to_dot(result.tree, [s.label for s in stats], max_nodes=1)
        # Only the root node should be present, and thus no edges.
        self.assertIn("root", dot)
        self.assertNotIn("->", dot)

    def test_save_tree_dot_file(self):
        result, stats = _small_search_result()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tree.dot")
            written = save_tree(result.tree, [s.label for s in stats], path)
            self.assertEqual(written, path)
            with open(written) as f:
                self.assertIn("digraph", f.read())

    def test_save_tree_png_fallback_without_graphviz(self):
        """When `dot` is unavailable, a .dot fallback is written."""
        result, stats = _small_search_result()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tree.png")
            written = save_tree(result.tree, [s.label for s in stats], path)
            # Either rendered PNG (graphviz present) or .dot fallback.
            self.assertTrue(written.endswith((".png", ".dot")))
            self.assertTrue(os.path.exists(written))


if __name__ == "__main__":
    unittest.main()
