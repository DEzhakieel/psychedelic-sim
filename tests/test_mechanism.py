import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psychedelic_sim.dynamics import STATE_SIZE, CognitiveDynamics
from psychedelic_sim.mechanism import (
    MechanismConfig,
    RingDynamics,
    association,
    critical_coupling,
    differentiation,
    format_mechanism,
    plot_mechanism,
    run_mechanism,
    scan_association,
    solve_fixed_point,
    stability_margin,
)
from psychedelic_sim.params import BASELINE_PARAMETERS, PARAMETER_NAMES, PROCESS_NAMES
from psychedelic_sim.reporting import write_mechanism_json


def small_config() -> MechanismConfig:
    return MechanismConfig(
        low=0.47,
        high=0.53,
        grid=3,
        seed=0,
        settle_steps=300,
        n_starts=2,
        samples=20,
        sample_every=2,
        cstar_low=0.0,
        cstar_high=1.0,
        cstar_samples=15,
    )


class TestAssociationMetrics(unittest.TestCase):
    def test_uniform_state_is_fully_associated(self):
        states = np.full((6, STATE_SIZE), 0.9)
        self.assertAlmostEqual(differentiation(states), 0.0)
        self.assertAlmostEqual(association(states), 1.0)

    def test_patterned_state_is_less_associated(self):
        pattern = np.tile(np.array([0.2, 1.0]), 4)
        states = np.tile(pattern, (5, 1))
        self.assertGreater(differentiation(states), 0.0)
        self.assertLess(association(states), 1.0)
        self.assertGreater(association(states), 0.0)

    def test_time_batch_shape(self):
        states = np.zeros((4, 3, 8))
        states[..., 0] = 1.0
        value = differentiation(states)
        self.assertGreater(value, 0.0)

    def test_requires_two_modules(self):
        with self.assertRaises(ValueError):
            differentiation(np.ones((4, 1)))


class TestRingDynamics(unittest.TestCase):
    def test_eight_node_ring_matches_full_model(self):
        true = CognitiveDynamics()
        ring = RingDynamics(8)
        theta = BASELINE_PARAMETERS.copy()
        theta[3] = 0.5  # neutral coupling keeps the parameter bias at zero
        state = np.linspace(0.4, 1.2, STATE_SIZE)
        np.testing.assert_allclose(
            ring.vector_field(state, theta),
            true.vector_field(state, theta),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            ring.jacobian(state, theta),
            true.jacobian(state, theta),
            atol=1e-12,
        )

    def test_reduced_ring_integrates(self):
        ring = RingDynamics(4)
        theta = BASELINE_PARAMETERS.copy()
        state = np.array([0.5, 0.6, 0.7, 0.8])
        settled = ring.integrate(state, theta, dt=0.01, steps=100)
        self.assertEqual(settled.shape, (4,))
        self.assertTrue(np.all(np.isfinite(settled)))

    def test_invalid_sizes(self):
        with self.assertRaises(ValueError):
            RingDynamics(1)
        with self.assertRaises(ValueError):
            RingDynamics(4, bias=np.zeros(3))

    def test_fixed_point_and_margin(self):
        dynamics = CognitiveDynamics()
        theta = BASELINE_PARAMETERS.copy()
        theta[3] = 0.5
        fixed = solve_fixed_point(dynamics, theta)
        self.assertLess(float(np.linalg.norm(dynamics.vector_field(fixed, theta))), 1e-8)
        self.assertLess(stability_margin(dynamics, theta), 0.0)


class TestCriticalCoupling(unittest.TestCase):
    def test_full_model_boundary(self):
        value = critical_coupling(
            CognitiveDynamics(), samples=21, low=0.2, high=0.8
        )
        self.assertIsNotNone(value)
        self.assertAlmostEqual(value, 0.4918, delta=0.005)

    def test_eight_and_four_node_rings_share_boundary(self):
        full = critical_coupling(CognitiveDynamics(), samples=21, low=0.2, high=0.8)
        eight = critical_coupling(RingDynamics(8), samples=21, low=0.2, high=0.8)
        four = critical_coupling(RingDynamics(4), samples=21, low=0.2, high=0.8)
        self.assertIsNotNone(four)
        self.assertAlmostEqual(four, eight, delta=1e-6)
        self.assertAlmostEqual(four, full, delta=0.005)

    def test_two_node_ring_has_no_transition(self):
        self.assertIsNone(
            critical_coupling(RingDynamics(2), samples=21, low=0.2, high=0.8)
        )

    def test_leave_one_out_and_leave_one_in(self):
        full = critical_coupling(CognitiveDynamics(), samples=21, low=0.2, high=0.8)
        ones = np.ones(STATE_SIZE)
        ones[3] = 0.0
        leave_out = critical_coupling(
            CognitiveDynamics(coupling_mask=ones), samples=21, low=0.2, high=0.8
        )
        only = np.zeros(STATE_SIZE)
        only[0] = 1.0
        leave_in = critical_coupling(
            CognitiveDynamics(coupling_mask=only), samples=21, low=0.2, high=0.8
        )
        self.assertIsNotNone(leave_out)
        self.assertIsNotNone(leave_in)
        self.assertLess(abs(leave_out - full), 0.01)
        self.assertLess(leave_in - full, -0.05)


class TestCouplingMaskValidation(unittest.TestCase):
    def test_mask_changes_diffusion(self):
        theta = BASELINE_PARAMETERS.copy()
        theta[PARAMETER_NAMES.index("C")] = 0.8
        state = np.array([0.3, 1.1, 0.4, 0.9, 0.3, 1.1, 0.4, 0.9])
        plain = CognitiveDynamics()
        masked = CognitiveDynamics(coupling_mask=np.zeros(STATE_SIZE))
        self.assertFalse(
            np.allclose(
                plain.vector_field(state, theta),
                masked.vector_field(state, theta),
            )
        )

    def test_identity_mask_matches_default(self):
        theta = BASELINE_PARAMETERS.copy()
        state = np.linspace(0.2, 1.4, STATE_SIZE)
        plain = CognitiveDynamics()
        masked = CognitiveDynamics(coupling_mask=np.ones(STATE_SIZE))
        np.testing.assert_allclose(
            plain.vector_field(state, theta),
            masked.vector_field(state, theta),
        )

    def test_invalid_masks(self):
        with self.assertRaises(ValueError):
            CognitiveDynamics(coupling_mask=np.ones(3))
        with self.assertRaises(ValueError):
            CognitiveDynamics(coupling_mask=-np.ones(STATE_SIZE))
        with self.assertRaises(ValueError):
            CognitiveDynamics(coupling_mask=np.full(STATE_SIZE, np.nan))


class TestScanAssociation(unittest.TestCase):
    def test_scan_structure(self):
        scan = scan_association(
            [0.45, 0.55],
            analyze=False,
            n_starts=2,
            settle_steps=100,
            samples=10,
            sample_every=2,
        )
        self.assertEqual(len(scan.points), 2)
        self.assertEqual(len(scan.values()), 2)
        for point in scan.points:
            self.assertGreaterEqual(point.association, 0.0)
            self.assertLessEqual(point.association, 1.0)
        self.assertIsNotNone(scan.cstar)

    def test_requires_two_values(self):
        with self.assertRaises(ValueError):
            scan_association([0.5])


class TestRunMechanism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_mechanism(small_config())

    def test_transition_located(self):
        self.assertIsNotNone(self.result.cstar)
        self.assertAlmostEqual(self.result.cstar, 0.4918, delta=0.01)
        self.assertLess(self.result.lambda2, 0.0)
        self.assertGreater(self.result.mu2, 0.0)
        self.assertEqual(len(self.result.baseline.points), 3)

    def test_ablation_table(self):
        self.assertEqual(len(self.result.ablations), 2 * len(PROCESS_NAMES))
        leave_out = [
            item for item in self.result.ablations if item.kind == "leave-one-out"
        ]
        leave_in = [
            item for item in self.result.ablations if item.kind == "leave-one-in"
        ]
        self.assertEqual(len(leave_out), len(PROCESS_NAMES))
        self.assertEqual(len(leave_in), len(PROCESS_NAMES))
        for item in leave_out:
            self.assertIsNotNone(item.cstar)
            self.assertLess(abs(item.shift), 0.01)
        for item in leave_in:
            self.assertIsNotNone(item.cstar)
            self.assertLess(item.shift, -0.05)

    def test_axis_interventions(self):
        self.assertEqual(len(self.result.axis_interventions), 12)
        axes = {item.axis for item in self.result.axis_interventions}
        self.assertTrue({"A", "M", "R"}.issubset(axes))
        for item in self.result.axis_interventions:
            if item.cstar is None:
                self.assertIn(
                    item.status, {"always stable", "always unstable"}
                )

    def test_reconstruction(self):
        by_nodes = {item.n_nodes: item for item in self.result.reconstructions}
        self.assertTrue(by_nodes[4].matches)
        self.assertAlmostEqual(by_nodes[4].cstar, self.result.cstar, delta=0.01)
        self.assertFalse(by_nodes[2].matches)
        self.assertFalse(by_nodes[3].matches)
        self.assertEqual(len(self.result.minimal.points), 3)

    def test_format_contains_sections(self):
        text = format_mechanism(self.result)
        for heading in (
            "Find the transition",
            "Perturb one component",
            "Freeze one mechanism",
            "Reconstruct",
            "Reading",
        ):
            self.assertIn(heading, text)
        self.assertIn("period-4 pattern", text)

    def test_json_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_mechanism_json(self.result, Path(tmp) / "mechanism")
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["cstar"], self.result.cstar)
            self.assertEqual(len(payload["ablations"]), 16)
            self.assertEqual(len(payload["axis_interventions"]), 12)
            self.assertEqual(len(payload["reconstructions"]), 6)

    def test_plot_writes_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_mechanism(self.result, Path(tmp) / "mechanism.png")
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".png")


class TestMechanismConfigValidation(unittest.TestCase):
    def test_invalid_configs(self):
        with self.assertRaises(ValueError):
            MechanismConfig(low=0.6, high=0.4)
        with self.assertRaises(ValueError):
            MechanismConfig(grid=2)
        with self.assertRaises(ValueError):
            MechanismConfig(base_params=(0.5, 0.5))
        with self.assertRaises(ValueError):
            MechanismConfig(base_params=(1.2,) + (0.5,) * 9)
        with self.assertRaises(ValueError):
            MechanismConfig(n_starts=1)
        with self.assertRaises(ValueError):
            MechanismConfig(samples=0)
        with self.assertRaises(ValueError):
            MechanismConfig(cstar_low=0.7, cstar_high=0.3)
        with self.assertRaises(ValueError):
            MechanismConfig(cstar_samples=4)
        with self.assertRaises(ValueError):
            MechanismConfig(reconstruction_tolerance=0.0)


if __name__ == "__main__":
    unittest.main()
