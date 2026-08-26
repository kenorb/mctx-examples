import os
import tempfile
import unittest

from mctx_seq.sequential import run_sequential
from mctx_seq.store import Store


class TestSequential(unittest.TestCase):
    temp_dir: tempfile.TemporaryDirectory
    db_path: str
    store: Store

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_seq.sqlite")
        self.store = Store(self.db_path)

    def tearDown(self):
        self.store.close()
        self.temp_dir.cleanup()

    def test_run_sequential_fresh_and_followup(self):
        ranges = [(1, 100), (101, 200), (201, 300)]
        # First session: run 2 steps
        records1 = run_sequential(
            ranges=ranges,
            store=self.store,
            total=300,
            interval=100,
            time_cost_scale=100.0,
            num_simulations=32,
            discount_factor=0.7,
            seed=42,
            max_steps=2,
        )
        self.assertEqual(len(records1), 2)
        # Verify 2 records written to DB
        self.assertEqual(self.store.measurement_count(), 2)

        # Second session: run remaining / all ranges with history available
        records2 = run_sequential(
            ranges=ranges,
            store=self.store,
            total=300,
            interval=100,
            time_cost_scale=100.0,
            num_simulations=32,
            discount_factor=0.7,
            seed=43,
            max_steps=3,
        )
        self.assertEqual(len(records2), 3)
        # In second session, first steps should use history
        self.assertFalse(records2[0].was_predicted)


if __name__ == "__main__":
    unittest.main()
