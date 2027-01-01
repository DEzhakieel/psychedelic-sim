import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psychedelic_sim.params import BASELINE_PARAMETERS, PARAMETER_NAMES
from psychedelic_sim.regime_map import (
    RegimeMapConfig,
    _cell_edges,
    format_regime_map,
    plot_regime_map,
    run_regime_map,
)
from psychedelic_sim.reporting import write_regime_map_json
from psychedelic_sim.sysid import SysIDConfig


def small_config() -> RegimeMapConfig:
    return RegimeMapConfig(
        e_values=(0.5, 0.8),
        c_values=(0.5, 0.8),
        n_starts=2,
        transient_steps=5,
        lyapunov_steps=4,
        lyapunov_starts=1,
        seed=11,
        sysid=SysIDConfig(n_trajectories=4, steps=4, degree=1, seed=2),
    )


def true_only_config() -> RegimeMapConfig:
    return RegimeMapConfig(
        e_values=(0.5, 0.8),
        c_values=(0.5,),
        n_starts=2,
        transient_steps=5,
        lyapunov_steps=4,
        lyapunov_starts=1,
        seed=11,
        compare_identified=False,
    )


class TestRegimeMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_regime_map(small_config())

    def test_grid_shapes(self):
        self.assertEqual(self.result.n_points, 4)
        self.assertEqual(self.result.label_grid("true").shape, (2, 2))
        self.assertEqual(self.result.label_grid("estimated").shape, (2, 2))
        self.assertEqual(self.result.attractor_grid("true").dtype.kind, "i")
        self.assertEqual(self.result.lyapunov_grid("estimated").dtype.kind, "f")

    def test_agreement_and_confusion(self):
        self.assertGreaterEqual(self.result.agreement, 0.0)
        self.assertLessEqual(self.result.agreement, 1.0)
        self.assertEqual(sum(self.result.confusion().values()), 4)

    def test_theta_at_changes_only_e_and_c(self):
        config = small_config()
        theta = config.theta_at(0.8, 0.6)
        e_index = PARAMETER_NAMES.index("E")
        c_index = PARAMETER_NAMES.index("C")
        self.assertAlmostEqual(theta[e_index], 0.8)
        self.assertAlmostEqual(theta[c_index], 0.6)
        for index, name in enumerate(PARAMETER_NAMES):
            if name in {"E", "C"}:
                continue
            self.assertAlmostEqual(theta[index], BASELINE_PARAMETERS[index])

    def test_summary_structure(self):
        summary = self.result.summary()
        self.assertEqual(len(summary["grid"]), 4)
        self.assertIn("identification", summary)
        self.assertIn("increment_r2", summary["identification"])
        self.assertIn("confusion", summary)
        self.assertEqual(summary["n_points"], 4)

    def test_format_contains_both_maps(self):
        text = format_regime_map(self.result)
        self.assertIn("True dynamics", text)
        self.assertIn("Identified dynamics", text)
        self.assertIn("Regime agreement", text)
        self.assertIn("rows: exploration E", text)

    def test_plot_writes_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_regime_map(self.result, Path(tmp) / "regime_map.png")
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".png")

    def test_json_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_regime_map_json(self.result, Path(tmp) / "map")
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["n_points"], 4)
            self.assertEqual(len(payload["grid"]), 4)
            self.assertIn("true", payload["grid"][0])
            self.assertIn("estimated", payload["grid"][0])

    def test_validation(self):
        with self.assertRaises(ValueError):
            RegimeMapConfig(e_values=())
        with self.assertRaises(ValueError):
            RegimeMapConfig(c_values=(1.2,))
        with self.assertRaises(ValueError):
            RegimeMapConfig(n_starts=1)
        with self.assertRaises(ValueError):
            RegimeMapConfig(chaos_threshold=-0.1)


class TestCellEdges(unittest.TestCase):
    def test_regular_grid_edges_center_cells_on_coordinates(self):
        values = [0.0, 0.5, 1.0]
        edges = _cell_edges(values)
        self.assertEqual(len(edges), len(values) + 1)
        np.testing.assert_allclose(edges, [-0.25, 0.25, 0.75, 1.25])
        np.testing.assert_allclose(0.5 * (edges[:-1] + edges[1:]), values)

    def test_irregular_grid_uses_midpoint_boundaries(self):
        values = [0.0, 0.1, 0.4, 1.0]
        edges = _cell_edges(values)
        np.testing.assert_allclose(edges, [-0.05, 0.05, 0.25, 0.70, 1.30])
        self.assertTrue(np.all(np.diff(edges) > 0.0))
        for value, low, high in zip(values, edges[:-1], edges[1:]):
            self.assertGreater(value, low)
            self.assertLess(value, high)

    def test_single_coordinate_has_unit_width(self):
        np.testing.assert_allclose(_cell_edges([0.7]), [0.2, 1.2])


class TestTrueOnlyRegimeMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_regime_map(true_only_config())

    def test_skips_identification(self):
        self.assertIsNone(self.result.identification)
        self.assertIsNone(self.result.agreement)
        self.assertEqual(self.result.confusion(), {})
        for point in self.result.points:
            self.assertIsNone(point.estimated)
            self.assertIsNone(point.same_regime)

    def test_true_grids_still_available(self):
        self.assertEqual(self.result.label_grid("true").shape, (2, 1))
        self.assertEqual(self.result.attractor_grid("true").shape, (2, 1))
        self.assertEqual(self.result.lyapunov_grid("true").dtype.kind, "f")
        with self.assertRaises(ValueError):
            self.result.label_grid("estimated")

    def test_summary_has_no_identification(self):
        summary = self.result.summary()
        self.assertFalse(summary["config"]["compare_identified"])
        self.assertNotIn("identification", summary)
        self.assertNotIn("agreement", summary)
        self.assertEqual(len(summary["grid"]), 2)
        self.assertIsNone(summary["grid"][0]["estimated"])
        self.assertIsNone(summary["grid"][0]["same_regime"])

    def test_format_single_panel_and_census(self):
        text = format_regime_map(self.result)
        self.assertIn("True dynamics", text)
        self.assertNotIn("Identified dynamics", text)
        self.assertIn("Regime census", text)
        self.assertIn("Only the true dynamics were swept", text)

    def test_plot_single_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_regime_map(self.result, Path(tmp) / "true_only.png")
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".png")

    def test_json_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_regime_map_json(self.result, Path(tmp) / "true_map")
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["n_points"], 2)
            self.assertNotIn("identification", payload)
            self.assertIsNone(payload["grid"][0]["estimated"])


if __name__ == "__main__":
    unittest.main()
