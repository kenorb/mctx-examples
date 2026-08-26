import unittest
from mctx_seq.measure import RangeStats, make_ranges, measure_range


class TestMeasure(unittest.TestCase):
    def test_make_ranges_exact(self):
        ranges = make_ranges(total=30, interval=10)
        self.assertEqual(ranges, [(1, 10), (11, 20), (21, 30)])

    def test_make_ranges_non_exact(self):
        ranges = make_ranges(total=25, interval=10)
        self.assertEqual(ranges, [(1, 10), (11, 20), (21, 25)])

    def test_make_ranges_invalid_args(self):
        with self.assertRaises(ValueError):
            make_ranges(total=0, interval=10)
        with self.assertRaises(ValueError):
            make_ranges(total=10, interval=0)
        with self.assertRaises(ValueError):
            make_ranges(total=10, interval=-5)

    def test_range_stats_reward(self):
        stat = RangeStats(start=1, end=1000, zero_lines=200, seconds=0.05)
        self.assertAlmostEqual(stat.reward(time_cost_scale=1000.0), 200 - 1000.0 * 0.05)
        self.assertEqual(stat.label, "seq 1 1000")

    def test_measure_range_real(self):
        stat = measure_range(1, 100)
        # numbers in [1, 100] containing '0': 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 -> exactly 10
        self.assertEqual(stat.start, 1)
        self.assertEqual(stat.end, 100)
        self.assertEqual(stat.zero_lines, 10)
        self.assertGreater(stat.seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
