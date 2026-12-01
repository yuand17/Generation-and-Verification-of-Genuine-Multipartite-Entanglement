"""Exercise the optional NumPy simulation from a clean working directory."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "1D_cluster_state_stabilizer.py"


@unittest.skipUnless(importlib.util.find_spec("numpy"), "simulation requires NumPy")
class SimulationCLI(unittest.TestCase):
    def run_cli(self, cwd, *arguments):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *arguments],
            cwd=cwd, capture_output=True, text=True, timeout=30,
        )

    def test_short_seeded_run_and_collision(self):
        arguments = ["4", "Both", "--shots", "16", "--seed", "7"]
        with TemporaryDirectory() as work:
            first, second = (Path(work) / name for name in ("one", "two"))
            for directory in (first, second):
                result = self.run_cli(work, *arguments, "--output-dir", str(directory))
                self.assertEqual(result.returncode, 0, result.stderr)
            metadata = json.loads((first / "run.json").read_text())
            self.assertEqual(metadata["shots_per_setting"], 16)
            self.assertEqual(metadata["seed"], 7)
            for parity in range(2):
                name = f"1D_cluster_state_n=4_{parity}mod2_Both.csv"
                snapshot = (first / name).read_bytes()
                self.assertEqual(len(snapshot.splitlines()), 4)
                self.assertEqual(snapshot, (second / name).read_bytes())
            collision = self.run_cli(work, *arguments, "--output-dir", str(first))
            self.assertNotEqual(collision.returncode, 0)
            self.assertIn("already exists", collision.stderr)
            self.assertEqual((first / name).read_bytes(), snapshot)

    def test_default_output_leaves_archive_untouched(self):
        with TemporaryDirectory() as work:
            result = self.run_cli(work, "2", "None", "--shots", "1")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(list((Path(work) / "runs").glob("*/run.json"))), 1)
            self.assertFalse((Path(work) / "data").exists())
