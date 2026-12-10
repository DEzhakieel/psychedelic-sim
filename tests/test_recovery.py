import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psychedelic_sim.dynamics import CognitiveDynamics
from psychedelic_sim.params import BASELINE_PARAMETERS, PARAMETER_NAMES
from psychedelic_sim.recovery import (
    RecoveryConfig,
    format_recovery,
    measure_recovery,
    plot_recovery,
    run_recovery,
)
from psychedelic_sim.reporting import write_recovery_json


def small_config() -> RecoveryConfig:
    return RecoveryConfig(
        axis="E",
        low=0.45,
        high=0.65,
        grid=3,
        settle_steps=200,
        max_steps=800,
        n_trials=2,
        seed=1,
    )


class TestMeasureRecovery(unittest.TestCase):
    def test_stable_state_recovers(self):
        theta = BASELINE_PARAMETERS.copy()
        theta[PARAMETER_NAMES.index("E")] = 0.40
        trials = measure_recovery(
            CognitiveDynamics(),
            theta,
            dt=0.01,
            settle_steps=300,
            perturb=0.1,
            tolerance=0.1,
            max_steps=3000,
            n_trials=2,
            seed=3,
        )
        self.assertEqual(len(trials), 2)
        recovered = [trial for trial in trials if trial.recovered]
        self.assertGreaterEqual(len(recovered), 1)
        for trial in recovered:
            self.assertGreater(trial.tau, 0.0)
            self.assertTrue(np.isfinite(trial.tau))
        finite_rates = [
            trial.decay_rate for trial in trials if np.isfinite(trial.decay_rate)
        ]
        self.assertTrue(finite_rates)
        self.assertTrue(any(rate > 0.0 for rate in finite_rates))

    def test_slower_recovery_near_critical_point(self):
        # Baseline E=0.5 sits next to a near-zero eigenvalue (max Re ~ -0.011),
        # while E=0.4 is comfortably stable. The perturbed twin should relax
        # measurably slower at the critical end.
        def mean_rate(value: float) -> float:
            theta = BASELINE_PARAMETERS.copy()
            theta[PARAMETER_NAMES.index("E")] = value
            trials = measure_recovery(
                CognitiveDynamics(),
                theta,
                dt=0.01,
                settle_steps=300,
                perturb=0.1,
                tolerance=0.1,
                max_steps=3000,
                n_trials=2,
                seed=5,
            )
            rates = [
                trial.decay_rate
                for trial in trials
                if np.isfinite(trial.decay_rate)
            ]
            self.assertTrue(rates)
            return float(np.mean(rates))

        fast = mean_rate(0.40)
        slow = mean_rate(0.50)
        self.assertGreater(fast, slow)
        self.assertGreater(fast, 0.1)

    def test_invalid_inputs(self):
        dynamics = CognitiveDynamics()
        with self.assertRaises(ValueError):
            measure_recovery(dynamics, BASELINE_PARAMETERS, perturb=0.0)
        with self.assertRaises(ValueError):
            measure_recovery(dynamics, BASELINE_PARAMETERS, tolerance=1.0)
        with self.assertRaises(ValueError):
            measure_recovery(dynamics, BASELINE_PARAMETERS, max_steps=0)
        with self.assertRaises(ValueError):
            measure_recovery(dynamics, BASELINE_PARAMETERS, n_trials=0)


class TestRecoverySweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_recovery(small_config())

    def test_grid_shape(self):
        self.assertEqual(self.result.n_points, 3)
        self.assertEqual(self.result.tau_values().shape, (3,))
        self.assertEqual(len(self.result.points), 3)

    def test_theta_at_changes_only_axis(self):
        theta = small_config().theta_at(0.6)
        index = PARAMETER_NAMES.index("E")
        self.assertAlmostEqual(theta[index], 0.6)
        self.assertEqual(theta.shape, (len(PARAMETER_NAMES),))
        for position, name in enumerate(PARAMETER_NAMES):
            if name == "E":
                continue
            self.assertAlmostEqual(theta[position], BASELINE_PARAMETERS[position])

    def test_summary_structure(self):
        summary = self.result.summary()
        self.assertEqual(summary["n_points"], 3)
        self.assertEqual(len(summary["points"]), 3)
        self.assertEqual(summary["config"]["axis"], "E")
        self.assertIn("slowing_factor", summary)
        self.assertIn("tau_median", summary["points"][0])

    def test_format_contains_recovery_info(self):
        text = format_recovery(self.result)
        self.assertIn("Critical slowing down", text)
        self.assertIn("recovery sweep", text)
        self.assertIn("tau(thr)", text)

    def test_json_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_recovery_json(self.result, Path(tmp) / "recovery")
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["n_points"], 3)
            self.assertEqual(len(payload["points"]), 3)

    def test_plot_writes_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_recovery(self.result, Path(tmp) / "recovery.png")
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".png")


class TestRecoveryConfigValidation(unittest.TestCase):
    def test_invalid_configs(self):
        with self.assertRaises(ValueError):
            RecoveryConfig(axis="Z")
        with self.assertRaises(ValueError):
            RecoveryConfig(low=0.9, high=0.2)
        with self.assertRaises(ValueError):
            RecoveryConfig(grid=1)
        with self.assertRaises(ValueError):
            RecoveryConfig(perturb=-0.1)
        with self.assertRaises(ValueError):
            RecoveryConfig(tolerance=0.0)
        with self.assertRaises(ValueError):
            RecoveryConfig(max_steps=0)
        with self.assertRaises(ValueError):
            RecoveryConfig(n_trials=0)


if __name__ == "__main__":
    unittest.main()
