import os
import subprocess
import sys
import tempfile
import unittest


class TestCLI(unittest.TestCase):
    temp_dir: tempfile.TemporaryDirectory
    db_path: str

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "cli_test.sqlite")

    def tearDown(self):
        self.temp_dir.cleanup()

    def _run_cli(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-m", "mctx_seq.main", "--db", self.db_path] + args
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    def test_cli_plan(self):
        res = self._run_cli(["plan", "--total", "300", "--interval", "100", "--simulations", "32"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("Priority ranking", res.stdout)
        self.assertIn("mctx recommends executing", res.stdout)

    def test_cli_run_and_report(self):
        res_run = self._run_cli(["run", "--total", "300", "--interval", "100", "--steps", "2", "--simulations", "32"])
        self.assertEqual(res_run.returncode, 0, msg=res_run.stderr)
        self.assertIn("Step 1/2", res_run.stdout)
        self.assertIn("Step 2/2", res_run.stdout)

        res_rep = self._run_cli(["report"])
        self.assertEqual(res_rep.returncode, 0, msg=res_rep.stderr)
        self.assertIn("Per-range averages", res_rep.stdout)
        self.assertIn("Recent runs", res_rep.stdout)

    def test_cli_validation_max_ranges(self):
        # 40 ranges > 31 limit -> should error without running
        res = self._run_cli(["plan", "--total", "400", "--interval", "10"])
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Cannot schedule 40 ranges", res.stderr)

    def test_cli_validation_invalid_steps(self):
        res = self._run_cli(["run", "--total", "100", "--interval", "50", "--steps", "0"])
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("--steps must be at least 1", res.stderr)


if __name__ == "__main__":
    unittest.main()
