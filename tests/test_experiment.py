import unittest

from psychedelic_sim.experiment import ExperimentConfig, run_experiment
from psychedelic_sim.params import (
    PARAMETER_NAMES,
    PROCESS_COLUMNS,
    PROCESS_NAMES,
    THETA_COLUMNS,
)


def small_config() -> ExperimentConfig:
    return ExperimentConfig(
        duration=20.0,
        dt=0.02,
        seed=11,
        checkpoints=4,
        n_starts=6,
        transient_steps=2000,
        lyapunov_steps=800,
        lyapunov_starts=1,
        cluster_tolerance=0.4,
        record_every=5,
    )


class TestExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_experiment(small_config())

    def test_result_shapes(self):
        result = self.result
        self.assertEqual(len(PARAMETER_NAMES), 10)
        self.assertEqual(result.thetas.shape[1], len(PARAMETER_NAMES))
        self.assertEqual(result.states.shape[1], len(PROCESS_NAMES))
        self.assertEqual(len(result.times), len(result.thetas))
        self.assertEqual(len(result.times), len(result.states))
        self.assertEqual(len(result.checkpoints), 4)

    def test_phase_rows_schema(self):
        rows = self.result.phase_rows()
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            set(rows[0]),
            {"alpha", *PARAMETER_NAMES, "lyapunov", "n_attractors", "regime"},
        )
        self.assertIn(rows[0]["regime"], {"stable", "multistable", "chaotic"})

    def test_trajectory_rows_schema(self):
        rows = self.result.trajectory_rows()
        self.assertEqual(rows[0]["t"], 0.0)
        self.assertEqual(set(rows[0]), {"t", *THETA_COLUMNS, *PROCESS_COLUMNS})
        self.assertEqual(len(rows[0]), 1 + len(PARAMETER_NAMES) + len(PROCESS_NAMES))
        self.assertEqual(rows[0]["theta_S"], 0.5)
        self.assertEqual(rows[0]["x_S"], 0.0)

    def test_transitions_and_settle(self):
        for transition in self.result.transitions:
            self.assertIn("from_regime", transition)
            self.assertIn("to_regime", transition)
            self.assertIn("alpha", transition)
            self.assertGreaterEqual(transition["E"], 0.0)
            self.assertLessEqual(transition["E"], 1.0)
        self.assertIsInstance(self.result.passed_through_chaos, bool)
        self.assertIsInstance(self.result.new_attractor, bool)
        self.assertGreaterEqual(self.result.control_cluster, 0)
        self.assertGreaterEqual(self.result.final_cluster, 0)

    def test_seeded_runs_are_reproducible(self):
        first = run_experiment(small_config())
        second = run_experiment(small_config())
        self.assertTrue((first.states == second.states).all())
        self.assertTrue((first.thetas == second.thetas).all())
        self.assertEqual(first.settle.regime, second.settle.regime)
        self.assertAlmostEqual(first.settle.lyapunov, second.settle.lyapunov)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            ExperimentConfig(checkpoints=1)
        with self.assertRaises(ValueError):
            ExperimentConfig(settle_alpha=1.5)


if __name__ == "__main__":
    unittest.main()
