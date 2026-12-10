import unittest

import numpy as np

from psychedelic_sim.dynamics import STATE_SIZE, CognitiveDynamics
from psychedelic_sim.params import BASELINE_PARAMETERS, PARAMETER_NAMES


class TestDynamics(unittest.TestCase):
    def setUp(self):
        self.dynamics = CognitiveDynamics()
        self.theta = BASELINE_PARAMETERS.copy()

    def test_vector_field_shapes(self):
        single = self.dynamics.vector_field(np.zeros(STATE_SIZE), self.theta)
        batch = self.dynamics.vector_field(np.zeros((5, STATE_SIZE)), self.theta)
        self.assertEqual(single.shape, (STATE_SIZE,))
        self.assertEqual(batch.shape, (5, STATE_SIZE))

    def test_baseline_forcing(self):
        self.assertAlmostEqual(self.dynamics.forcing(self.theta), 0.8)

    def test_baseline_coefficients(self):
        coefficients = self.dynamics.coefficients(self.theta)
        self.assertAlmostEqual(coefficients["damping"], 0.9)
        self.assertAlmostEqual(coefficients["recurrence"], 0.0)
        self.assertAlmostEqual(coefficients["coupling"], 0.0)
        self.assertAlmostEqual(coefficients["self_stability"], 0.0)
        self.assertAlmostEqual(coefficients["grounding"], 0.0)
        self.assertAlmostEqual(coefficients["time_scale"], 1.0)
        self.assertAlmostEqual(coefficients["noise"], 0.0)

    def test_noise_requires_both_rng_and_n_axis(self):
        state = np.zeros(STATE_SIZE)
        quiet = self.theta.copy()
        loud = self.theta.copy()
        loud[PARAMETER_NAMES.index("N")] = 1.0

        deterministic = self.dynamics.rk4_step(state, loud, 0.01)
        self.assertTrue(
            np.allclose(deterministic, self.dynamics.rk4_step(state, quiet, 0.01))
        )
        noisy = self.dynamics.rk4_step(
            state, loud, 0.01, rng=np.random.default_rng(1)
        )
        self.assertFalse(np.allclose(noisy, deterministic))

    def test_jacobian_matches_finite_difference(self):
        state = np.array([0.2, -0.1, 0.4, 0.0, -0.3, 0.5, 0.1, -0.2])
        analytic = self.dynamics.jacobian(state, self.theta)
        epsilon = 1e-6
        numeric = np.empty((STATE_SIZE, STATE_SIZE))
        base = self.dynamics.vector_field(state, self.theta)
        for j in range(STATE_SIZE):
            perturbed = state.copy()
            perturbed[j] += epsilon
            numeric[:, j] = (
                self.dynamics.vector_field(perturbed, self.theta) - base
            ) / epsilon
        self.assertTrue(np.allclose(analytic, numeric, atol=1e-4))

    def test_rk4_step_and_batch_integration(self):
        state = np.zeros(STATE_SIZE)
        stepped = self.dynamics.rk4_step(state, self.theta, 0.01)
        self.assertEqual(stepped.shape, (STATE_SIZE,))
        batch = self.dynamics.integrate(
            np.zeros((3, STATE_SIZE)), self.theta, dt=0.01, steps=10
        )
        self.assertEqual(batch.shape, (3, STATE_SIZE))

    def test_invalid_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            self.dynamics.vector_field(np.zeros(3), self.theta)
        with self.assertRaises(ValueError):
            self.dynamics.vector_field(np.zeros(STATE_SIZE), np.zeros(3))


if __name__ == "__main__":
    unittest.main()
