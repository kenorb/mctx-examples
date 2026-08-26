import os
import tempfile
import unittest

from mctx_seq.measure import RangeStats
from mctx_seq.store import Store


class TestStore(unittest.TestCase):
    temp_dir: tempfile.TemporaryDirectory
    db_path: str
    store: Store

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "sub", "test.sqlite")
        self.store = Store(self.db_path)

    def tearDown(self):
        self.store.close()
        self.temp_dir.cleanup()

    def test_run_and_record(self):
        run_id = self.store.start_run(
            mode="plan", total=1000, interval=100, time_cost=1000.0
        )
        self.assertEqual(run_id, 1)

        stat1 = RangeStats(start=1, end=100, zero_lines=10, seconds=0.01)
        stat2 = RangeStats(start=101, end=200, zero_lines=19, seconds=0.01)

        self.store.record(run_id, step=None, stats=stat1)
        self.store.record(run_id, step=None, stats=stat2)

        self.assertEqual(self.store.measurement_count(), 2)

        averages = self.store.averages()
        self.assertEqual(len(averages), 2)
        self.assertEqual(averages[(1, 100)].zero_lines, 10)
        self.assertEqual(averages[(101, 200)].zero_lines, 19)

        report = self.store.report_rows()
        self.assertEqual(len(report), 2)
        self.assertEqual(report[0][0], 1)
        self.assertEqual(report[0][1], 100)
        self.assertEqual(report[0][2], 1)  # samples count

        runs = self.store.recent_runs()
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0][0], run_id)
        self.assertEqual(runs[0][1], "plan")
        self.assertEqual(runs[0][6], 2)  # measurements count

    def test_averages_multiple_runs(self):
        run_1 = self.store.start_run(
            mode="run", total=100, interval=100, time_cost=1000.0
        )
        run_2 = self.store.start_run(
            mode="run", total=100, interval=100, time_cost=1000.0
        )

        self.store.record(
            run_1, step=1, stats=RangeStats(1, 100, zero_lines=10, seconds=0.02)
        )
        self.store.record(
            run_2, step=1, stats=RangeStats(1, 100, zero_lines=12, seconds=0.04)
        )

        avg = self.store.averages()[(1, 100)]
        self.assertEqual(avg.zero_lines, 11)
        self.assertAlmostEqual(avg.seconds, 0.03)


if __name__ == "__main__":
    unittest.main()
