import unittest

from mctx_seq.measure import RangeStats
from mctx_seq.search import run_search


class TestSearch(unittest.TestCase):
    def test_ranking_prioritizes_higher_reward(self):
        # 3 ranges: action 1 has much higher zero count for same runtime
        stats = [
            RangeStats(start=1, end=10000, zero_lines=2620, seconds=0.01),
            RangeStats(start=10001, end=20000, zero_lines=3440, seconds=0.01),
            RangeStats(start=20001, end=30000, zero_lines=3000, seconds=0.01),
        ]
        result = run_search(
            stats,
            time_cost_scale=1000.0,
            num_simulations=128,
            discount_factor=0.7,
            seed=42,
        )
        self.assertEqual(result.best_action, 1)  # Range 10001-20000 has 3440 zeros
        self.assertEqual(result.ranking[0], 1)
        # 10001-20000 > 20001-30000 > 1-10000
        self.assertEqual(result.ranking[-1], 0)  # lowest reward is 1-10000

    def test_executed_mask_masks_prior_actions(self):
        stats = [
            RangeStats(start=1, end=10000, zero_lines=2620, seconds=0.01),
            RangeStats(start=10001, end=20000, zero_lines=3440, seconds=0.01),
            RangeStats(start=20001, end=30000, zero_lines=3000, seconds=0.01),
        ]
        # Mask out action 1 (bit 1 << 1 = 2)
        result = run_search(
            stats,
            time_cost_scale=1000.0,
            num_simulations=128,
            discount_factor=0.7,
            seed=42,
            executed_mask=(1 << 1),
        )
        # Action 1 was already done, next best should be action 2 (3000 zeros)
        self.assertEqual(result.best_action, 2)
        self.assertNotIn(1, result.ranking)
        self.assertEqual(result.ranking, [2, 0])

    def test_single_action(self):
        stats = [
            RangeStats(start=1, end=10000, zero_lines=2620, seconds=0.01),
        ]
        result = run_search(stats, num_simulations=32, seed=42)
        self.assertEqual(result.best_action, 0)
        self.assertEqual(result.ranking, [0])

    def test_max_actions_limit(self):
        stats = [
            RangeStats(start=i * 10, end=(i + 1) * 10, zero_lines=10, seconds=0.01)
            for i in range(32)
        ]
        with self.assertRaises(ValueError):
            run_search(stats)

    def test_all_done_mask_raises(self):
        stats = [
            RangeStats(start=1, end=10, zero_lines=1, seconds=0.01),
            RangeStats(start=11, end=20, zero_lines=1, seconds=0.01),
        ]
        with self.assertRaises(ValueError):
            run_search(stats, executed_mask=0b11)


if __name__ == "__main__":
    unittest.main()
