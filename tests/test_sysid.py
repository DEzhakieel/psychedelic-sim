import unittest

import numpy as np

from psychedelic_sim.dynamics import STATE_SIZE, CognitiveDynamics
from psychedelic_sim.params import BASELINE_PARAMETERS, PARAMETER_SIZE
from psychedelic_sim.sysid import (
    PolynomialFeatures,
    PolynomialMap,
    SysIDConfig,
    TransitionData,
    collect_transitions,
    identify_dynamics,
    polynomial_exponents,
    split_by_trajectory,
)


def brute_force_features(values: np.ndarray, degree: int) -> np.ndarray:
    exponents = polynomial_exponents(values.shape[1], degree)
    output = np.empty((len(values), len(exponents)), dtype=float)
    for term, powers in enumerate(exponents):
        column = np.ones(len(values), dtype=float)
        for index, exponent in enumerate(powers):
            if exponent:
                column *= values[:, index] ** exponent
        output[:, term] = column
    return output


class TestPolynomialFeatures(unittest.TestCase):
    def test_fast_paths_match_brute_force(self):
        rng = np.random.default_rng(0)
        values = rng.normal(size=(7, 4))
        for degree in (1, 2, 3):
            features = PolynomialFeatures(degree).fit(values)
            np.testing.assert_allclose(
                features.transform(values),
                brute_force_features(values, degree),
                rtol=1e-12,
                atol=1e-12,
            )

    def test_feature_counts(self):
        self.assertEqual(len(polynomial_exponents(3, 2)), 10)
        self.assertEqual(len(polynomial_exponents(19, 2)), 210)
        self.assertEqual(len(polynomial_exponents(19, 3)), 1540)


class TestPolynomialMap(unittest.TestCase):
    def test_fits_linear_increment(self):
        rng = np.random.default_rng(4)
        n = 400
        x = rng.normal(size=(n, STATE_SIZE))
        theta = rng.uniform(0.0, 1.0, size=(n, PARAMETER_SIZE))
        matrix = 0.9 * np.eye(STATE_SIZE) + 0.01 * rng.normal(size=(STATE_SIZE, STATE_SIZE))
        x_next = x @ matrix.T + 0.02
        data = TransitionData(
            x=x[:, :STATE_SIZE],
            theta=theta,
            x_next=x_next,
            trajectory_id=np.arange(n) // 20,
            dt=0.01,
        )
        model = PolynomialMap(degree=1, ridge=0.0).fit(data)
        self.assertGreater(model.r2(data), 0.999)
        self.assertGreater(model.increment_r2(data), 0.999)

    def test_estimated_map_enforces_training_dt(self):
        config = SysIDConfig(n_trajectories=6, steps=6, degree=2, seed=1)
        result = identify_dynamics(config)
        theta = BASELINE_PARAMETERS
        state = np.zeros(STATE_SIZE)
        result.model.rk4_step(state, theta, config.dt)
        with self.assertRaises(ValueError):
            result.model.rk4_step(state, theta, config.dt * 2.0)

    def test_integrate_matches_repeated_prediction(self):
        config = SysIDConfig(n_trajectories=6, steps=6, degree=2, seed=2)
        model = identify_dynamics(config).model
        theta = BASELINE_PARAMETERS
        state = np.full(STATE_SIZE, 0.1)
        expected = state.copy()
        for _ in range(3):
            expected = model.predict(expected, theta)
        actual = model.integrate(state, theta, dt=config.dt, steps=3)
        np.testing.assert_allclose(actual, expected)


class TestTransitionCollection(unittest.TestCase):
    def test_collects_finite_transitions(self):
        data = collect_transitions(
            CognitiveDynamics(),
            n_trajectories=5,
            steps=8,
            dt=0.01,
            seed=3,
        )
        self.assertEqual(data.x.shape, (40, STATE_SIZE))
        self.assertEqual(data.theta.shape, (40, PARAMETER_SIZE))
        self.assertTrue(np.all(np.isfinite(data.x_next)))

    def test_split_has_disjoint_trajectories(self):
        data = collect_transitions(
            CognitiveDynamics(),
            n_trajectories=10,
            steps=4,
            dt=0.01,
            seed=5,
        )
        train, test = split_by_trajectory(data, test_fraction=0.3, seed=1)
        self.assertTrue(
            set(train.trajectory_id.tolist()).isdisjoint(
                set(test.trajectory_id.tolist())
            )
        )
        self.assertEqual(len(train) + len(test), len(data))


class TestIdentifyDynamics(unittest.TestCase):
    def test_identifies_simulator_transitions(self):
        result = identify_dynamics(
            SysIDConfig(n_trajectories=80, steps=50, degree=2, seed=6)
        )
        self.assertEqual(result.report.n_features, 210)
        self.assertGreater(result.report.one_step_r2, 0.95)
        self.assertGreater(result.report.increment_r2, 0.8)
        self.assertIn("System identification", result.format())
        prediction = result.model.predict(
            np.zeros(STATE_SIZE), BASELINE_PARAMETERS
        )
        self.assertEqual(prediction.shape, (STATE_SIZE,))
        self.assertTrue(np.all(np.isfinite(prediction)))

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            SysIDConfig(n_trajectories=1)
        with self.assertRaises(ValueError):
            SysIDConfig(steps=0)
        with self.assertRaises(ValueError):
            SysIDConfig(theta_low=0.9, theta_high=0.2)
        with self.assertRaises(ValueError):
            SysIDConfig(degree=0)


if __name__ == "__main__":
    unittest.main()
