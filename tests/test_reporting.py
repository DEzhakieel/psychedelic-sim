import json
import tempfile
import unittest
from pathlib import Path

from psychedelic_sim.experiment import ExperimentConfig, run_experiment
from psychedelic_sim.reporting import (
    format_summary,
    write_csv,
    write_json,
    write_summary,
)


class TestReporting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_experiment(
            ExperimentConfig(
                duration=10.0,
                dt=0.02,
                seed=7,
                checkpoints=3,
                n_starts=4,
                transient_steps=1200,
                lyapunov_steps=500,
                lyapunov_starts=1,
                record_every=5,
            )
        )

    def test_summary_contains_phase_sections(self):
        text = format_summary(self.result)
        self.assertIn("Phase landscape", text)
        self.assertIn("Detected transitions", text)
        self.assertIn("Final settling region", text)
        self.assertIn("Girn et al.", text)

    def test_csv_exports_trajectory_and_phases(self):
        with tempfile.TemporaryDirectory() as tmp:
            trajectory, phases = write_csv(self.result, Path(tmp) / "run")
            self.assertTrue(trajectory.exists())
            self.assertTrue(phases.exists())
            self.assertEqual(trajectory.suffix, ".csv")
            self.assertTrue(phases.name.endswith("_phases.csv"))
            header = trajectory.read_text(encoding="utf-8").splitlines()[0].split(",")
            self.assertEqual(len(header), len(set(header)))
            self.assertIn("theta_S", header)
            self.assertIn("x_S", header)
            self.assertEqual(
                len(trajectory.read_text(encoding="utf-8").splitlines()), len(self.result.times) + 1
            )
            self.assertEqual(len(phases.read_text(encoding="utf-8").splitlines()), 4)

    def test_json_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(self.result, Path(tmp) / "run")
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("summary", payload)
            self.assertIn("trajectory", payload)
            self.assertIn("phase_landscape", payload["summary"])
            first = payload["trajectory"][0]
            self.assertIn("theta_S", first)
            self.assertIn("x_S", first)
            self.assertEqual(len(first), len(set(first)))

    def test_summary_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_summary(self.result, Path(tmp) / "summary.txt")
            self.assertTrue(path.exists())
            self.assertIn("Dynamical Systems Experiment", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
