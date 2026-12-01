"""Regression checks for historical flattened checkpoints and witness normalization."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_archive import CHANNELS, DEFAULT_DATA, analyze, final_checkpoint


class ArchiveTests(unittest.TestCase):
    def test_default_text_command(self):
        script = DEFAULT_DATA.parent / "scripts" / "analyze_archive.py"
        output = subprocess.check_output([sys.executable, "-B", str(script)], text=True)
        self.assertEqual(output.splitlines()[0], "4 qubits, 12000 shots per setting, Both mode")

    def test_four_qubit_reference(self):
        result = analyze(DEFAULT_DATA, 4, "Both")
        exact = result["estimates"]["exact"]
        self.assertEqual(result["shots_per_setting"], 12000)
        self.assertAlmostEqual(exact["p_even"], 0.9837908725976425)
        self.assertAlmostEqual(exact["p_odd"], 0.9831654033928494)
        self.assertAlmostEqual(exact["witness_estimate"], -0.4669562759904919)
        self.assertAlmostEqual(exact["fidelity_lower_bound_estimate"], 0.9669562759904919)

    def test_modes_recover_their_own_columns(self):
        for mode, expected in CHANNELS.items():
            with self.subTest(mode=mode):
                self.assertEqual(tuple(analyze(DEFAULT_DATA, 4, mode)["estimates"]), expected)

    def test_short_seeded_run_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "run.json").write_text(json.dumps({
                "schema_version": 1, "qubits": 2, "mode": "None", "shots_per_setting": 8
            }), encoding="utf-8")
            for parity in (0, 1):
                (directory / f"1D_cluster_state_n=2_{parity}mod2_None.csv").write_text(
                    "1\n0.75\n", encoding="utf-8"
                )
            result = analyze(directory)
            self.assertEqual(result["shots_per_setting"], 8)
            self.assertEqual(result["estimates"]["after_readout"]["witness_estimate"], 0)
            with self.assertRaisesRegex(ValueError, "--mode differs"):
                analyze(directory, mode="Both")

    def test_reject_an_unfinished_or_appended_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.csv"
            for values in ("0\n0\n", "0\n0\n0.7\n0.3\n0\n0\n0.6\n0.2\n"):
                with self.subTest(values=values):
                    path.write_text(values, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "expected one run"):
                        final_checkpoint(path, width=2, shots=2)


if __name__ == "__main__":
    unittest.main()
