import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psychedelic_sim.causal import (
    CausalConfig,
    DoCell,
    Interaction,
    MainEffect,
    ThresholdCurve,
    format_causal,
    intervention_cell,
    plot_causal,
    run_causal,
    trajectory_novelty,
)
from psychedelic_sim.reporting import write_causal_json


def small_config() -> CausalConfig:
    return CausalConfig(
        seed=0,
        n_starts=2,
        settle_steps=200,
        samples=20,
        sample_every=2,
        novelty_threshold=0.005,
        threshold_e_range=(0.46, 0.58),
        threshold_grid=3,
    )


class TestTrajectoryNovelty(unittest.TestCase):
    def test_fixed_point_has_zero_novelty(self):
        states = np.full((10, 4, 8), 0.9)
        self.assertAlmostEqual(trajectory_novelty(states), 0.0)

    def test_oscillation_has_positive_novelty(self):
        time = np.arange(20)
        states = np.zeros((20, 2, 8))
        states[..., 0] = np.sin(time / 3.0)[:, None]
        self.assertGreater(trajectory_novelty(states), 0.0)

    def test_requires_two_samples(self):
        with self.assertRaises(ValueError):
            trajectory_novelty(np.zeros((1, 2, 8)))

    def test_requires_valid_shape(self):
        with self.assertRaises(ValueError):
            trajectory_novelty(np.zeros((2, 2, 2, 2)))


class TestInterventionCell(unittest.TestCase):
    def test_cell_is_deterministic(self):
        first = intervention_cell(
            0.5,
            0.5,
            0.5,
            seed=3,
            n_starts=2,
            settle_steps=100,
            samples=10,
            sample_every=2,
        )
        second = intervention_cell(
            0.5,
            0.5,
            0.5,
            seed=3,
            n_starts=2,
            settle_steps=100,
            samples=10,
            sample_every=2,
        )
        self.assertAlmostEqual(first.association, second.association)
        self.assertAlmostEqual(first.novelty, second.novelty)

    def test_cell_changes_with_intervention(self):
        low = intervention_cell(
            0.45,
            0.44,
            0.5,
            seed=3,
            n_starts=2,
            settle_steps=200,
            samples=20,
            sample_every=2,
        )
        high = intervention_cell(
            0.55,
            0.56,
            0.5,
            seed=3,
            n_starts=2,
            settle_steps=200,
            samples=20,
            sample_every=2,
        )
        self.assertNotAlmostEqual(low.association, high.association)

    def test_outcome_lookup(self):
        cell = DoCell(0.5, 0.5, 0.5, 0.9, 0.1, 0.11)
        self.assertAlmostEqual(cell.outcome("association"), 0.9)
        self.assertAlmostEqual(cell.outcome("novelty"), 0.1)
        self.assertAlmostEqual(cell.outcome("differentiation"), 0.11)
        with self.assertRaises(ValueError):
            cell.outcome("unknown")

    def test_invalid_levels(self):
        with self.assertRaises(ValueError):
            intervention_cell(1.2, 0.5, 0.5)
        with self.assertRaises(ValueError):
            intervention_cell(0.5, 0.5, 0.5, n_starts=1)
        with self.assertRaises(ValueError):
            intervention_cell(0.5, 0.5, 0.5, samples=0)


class TestRunCausal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_causal(small_config())

    def test_factorial_shape(self):
        self.assertEqual(len(self.result.cells), 8)
        self.assertEqual(len(self.result.main_effects), 6)
        self.assertEqual(len(self.result.conditional_effects), 24)
        self.assertEqual(len(self.result.interactions), 8)
        self.assertEqual(len(self.result.thresholds), 4)

    def test_interaction_matches_conditional_effects(self):
        for outcome in ("association", "novelty"):
            interaction = self.result.interaction(outcome, "CxE")
            r_levels = self.result.config.r_levels
            e_levels = self.result.config.e_levels
            expected = np.mean(
                [
                    self.result.conditional(
                        outcome, "C", f"E={e_levels[1]:g}, R={r:g}"
                    ).contrast
                    - self.result.conditional(
                        outcome, "C", f"E={e_levels[0]:g}, R={r:g}"
                    ).contrast
                    for r in r_levels
                ]
            )
            self.assertAlmostEqual(interaction.contrast, float(expected))

    def test_interaction_derivative(self):
        config = self.result.config
        for item in self.result.interactions:
            if item.factors == "CxE":
                span = (
                    (config.c_levels[1] - config.c_levels[0])
                    * (config.e_levels[1] - config.e_levels[0])
                )
            elif item.factors == "CxR":
                span = (
                    (config.c_levels[1] - config.c_levels[0])
                    * (config.r_levels[1] - config.r_levels[0])
                )
            elif item.factors == "ExR":
                span = (
                    (config.e_levels[1] - config.e_levels[0])
                    * (config.r_levels[1] - config.r_levels[0])
                )
            else:
                span = (
                    (config.c_levels[1] - config.c_levels[0])
                    * (config.e_levels[1] - config.e_levels[0])
                    * (config.r_levels[1] - config.r_levels[0])
                )
            self.assertAlmostEqual(item.derivative, item.contrast / span)

    def test_thresholds(self):
        for curve in self.result.thresholds:
            self.assertEqual(len(curve.e_values), 3)
            self.assertEqual(len(curve.novelty_values), 3)
            self.assertIn(
                curve.status, {"crossing", "always quiet", "always novel"}
            )
            if curve.status == "crossing":
                self.assertIsNotNone(curve.e_star)
                self.assertGreaterEqual(
                    curve.e_star, self.result.config.threshold_e_range[0]
                )
                self.assertLessEqual(
                    curve.e_star, self.result.config.threshold_e_range[1]
                )

    def test_format_and_json(self):
        text = format_causal(self.result)
        for heading in (
            "Causal intervention analysis",
            "Intervention cells",
            "Causal main effects",
            "Conditional causal effect of C",
            "Interaction terms",
            "Exploration threshold",
            "Reading",
        ):
            self.assertIn(heading, text)

        with tempfile.TemporaryDirectory() as tmp:
            path = write_causal_json(self.result, Path(tmp) / "causal")
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["cells"]), 8)
            self.assertEqual(len(payload["main_effects"]), 6)
            self.assertEqual(len(payload["conditional_effects"]), 24)
            self.assertEqual(len(payload["interactions"]), 8)
            self.assertEqual(len(payload["thresholds"]), 4)

    def test_plot_writes_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_causal(self.result, Path(tmp) / "causal.png")
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".png")


class TestCausalConfigValidation(unittest.TestCase):
    def test_invalid_configs(self):
        with self.assertRaises(ValueError):
            CausalConfig(c_levels=(0.55, 0.45))
        with self.assertRaises(ValueError):
            CausalConfig(c_levels=(0.45,))
        with self.assertRaises(ValueError):
            CausalConfig(e_levels=(-0.1, 0.5))
        with self.assertRaises(ValueError):
            CausalConfig(r_levels=(0.5, 1.2))
        with self.assertRaises(ValueError):
            CausalConfig(base_params=(0.5, 0.5))
        with self.assertRaises(ValueError):
            CausalConfig(base_params=(1.2,) + (0.5,) * 9)
        with self.assertRaises(ValueError):
            CausalConfig(n_starts=1)
        with self.assertRaises(ValueError):
            CausalConfig(samples=0)
        with self.assertRaises(ValueError):
            CausalConfig(novelty_threshold=-0.1)
        with self.assertRaises(ValueError):
            CausalConfig(threshold_e_range=(0.6, 0.4))
        with self.assertRaises(ValueError):
            CausalConfig(threshold_grid=1)


class TestEffectStructures(unittest.TestCase):
    def test_to_dict_shapes(self):
        main = MainEffect("novelty", "C", 0.1, 1.0).to_dict()
        self.assertEqual(main["outcome"], "novelty")
        interaction = Interaction(
            "novelty", "CxE", 0.1, 1.0, (("R=0.35", 0.1),)
        ).to_dict()
        self.assertEqual(interaction["detail"], [["R=0.35", 0.1]])
        curve = ThresholdCurve(
            0.5,
            0.5,
            (0.4, 0.5),
            (0.0, 0.1),
            (0.9, 0.8),
            0.45,
            "crossing",
            0.01,
        ).to_dict()
        self.assertEqual(curve["status"], "crossing")
        self.assertAlmostEqual(curve["E_star"], 0.45)


if __name__ == "__main__":
    unittest.main()
