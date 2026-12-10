import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psychedelic_sim.bifurcation import (
    BifurcationConfig,
    format_bifurcation,
    observable_value,
    plot_bifurcation,
    run_bifurcation,
)
from psychedelic_sim.params import BASELINE_PARAMETERS, PARAMETER_NAMES
from psychedelic_sim.reporting import write_bifurcation_json


def small_config(**overrides) -> BifurcationConfig:
    values = dict(
        axis="C",
        low=0.30,
        high=0.50,
        grid=3,
        branches=2,
        settle_steps=100,
        samples=10,
        sample_every=2,
        seed=1,
    )
    values.update(overrides)
    return BifurcationConfig(**values)


class TestObservable(unittest.TestCase):
    def test_observables(self):
        state = np.arange(1.0, 9.0)
        self.assertAlmostEqual(float(observable_value(state, "mean")), 4.5)
        self.assertAlmostEqual(float(observable_value(state, "norm")), float(np.linalg.norm(state)))
        self.assertAlmostEqual(float(observable_value(state, "S")), 1.0)
        self.assertAlmostEqual(float(observable_value(state, "GI")), 8.0)
        with self.assertRaises(ValueError):
            observable_value(state, "nope")


class TestBifurcation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_bifurcation(small_config())

    def test_slice_shapes(self):
        self.assertEqual(self.result.n_slices, 3)
        for item in self.result.slices:
            self.assertEqual(item.observables.shape, (2, 10))
            self.assertEqual(item.theta.shape, (len(PARAMETER_NAMES),))
            self.assertLessEqual(item.y_min, item.y_median)
            self.assertLessEqual(item.y_median, item.y_max)
            self.assertAlmostEqual(item.spread, item.y_max - item.y_min)

    def test_theta_at_changes_only_axis(self):
        theta = small_config().theta_at(0.42)
        index = PARAMETER_NAMES.index("C")
        self.assertAlmostEqual(theta[index], 0.42)
        for position, name in enumerate(PARAMETER_NAMES):
            if name == "C":
                continue
            self.assertAlmostEqual(theta[position], BASELINE_PARAMETERS[position])

    def test_observable_variants(self):
        for observable in ("mean", "norm", "SM"):
            result = run_bifurcation(small_config(observable=observable))
            self.assertEqual(result.n_slices, 3)
            self.assertEqual(result.config.observable, observable)

    def test_summary_structure(self):
        summary = self.result.summary()
        self.assertEqual(summary["n_slices"], 3)
        self.assertEqual(len(summary["slices"]), 3)
        self.assertEqual(summary["config"]["axis"], "C")
        self.assertIn("spread", summary["slices"][0])
        self.assertIn("observables", summary["slices"][0])

    def test_format_contains_info(self):
        text = format_bifurcation(self.result)
        self.assertIn("Bifurcation diagram", text)
        self.assertIn("y_median", text)
        self.assertIn("Widest spread", text)

    def test_json_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_bifurcation_json(self.result, Path(tmp) / "bifurcation")
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["n_slices"], 3)
            self.assertEqual(len(payload["slices"]), 3)

    def test_plot_writes_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_bifurcation(self.result, Path(tmp) / "bifurcation.png")
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".png")


class TestBifurcationConfigValidation(unittest.TestCase):
    def test_invalid_configs(self):
        with self.assertRaises(ValueError):
            BifurcationConfig(axis="Z")
        with self.assertRaises(ValueError):
            BifurcationConfig(low=0.9, high=0.2)
        with self.assertRaises(ValueError):
            BifurcationConfig(grid=1)
        with self.assertRaises(ValueError):
            BifurcationConfig(observable="nope")
        with self.assertRaises(ValueError):
            BifurcationConfig(samples=0)
        with self.assertRaises(ValueError):
            BifurcationConfig(sample_every=0)
        with self.assertRaises(ValueError):
            BifurcationConfig(branches=0)
        with self.assertRaises(ValueError):
            BifurcationConfig(settle_steps=-1)


if __name__ == "__main__":
    unittest.main()
