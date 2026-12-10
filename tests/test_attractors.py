import unittest

import numpy as np

from psychedelic_sim.attractors import (
    analyze_attractors,
    cluster_states,
    estimate_largest_lyapunov,
    nearest_cluster,
)
from psychedelic_sim.dynamics import STATE_SIZE, CognitiveDynamics
from psychedelic_sim.params import BASELINE_PARAMETERS
from psychedelic_sim.profiles import get_profile


class TestAttractors(unittest.TestCase):
    def test_cluster_states_merges_nearby_points(self):
        states = np.array(
            [
                [0.0] * STATE_SIZE,
                [0.01] + [0.0] * (STATE_SIZE - 1),
                [2.0] * STATE_SIZE,
                [2.01] + [2.0] * (STATE_SIZE - 1),
            ]
        )
        centers, counts = cluster_states(states, tolerance=0.2)
        self.assertEqual(len(centers), 2)
        self.assertEqual(sorted(counts.tolist()), [2, 2])

    def test_baseline_is_stable(self):
        dynamics = CognitiveDynamics()
        analysis = analyze_attractors(
            dynamics,
            BASELINE_PARAMETERS,
            n_starts=6,
            seed=5,
            dt=0.01,
            transient_steps=3000,
            lyapunov_steps=1000,
            lyapunov_starts=1,
            cluster_tolerance=0.4,
        )
        self.assertEqual(analysis.regime, "stable")
        self.assertEqual(analysis.n_attractors, 1)
        self.assertLess(analysis.lyapunov, 0.0)
        self.assertEqual(len(analysis.lyapunov_values), 1)

    def test_intense_target_is_chaotic(self):
        dynamics = CognitiveDynamics()
        analysis = analyze_attractors(
            dynamics,
            get_profile("intense").as_array(),
            n_starts=6,
            seed=5,
            dt=0.01,
            transient_steps=3000,
            lyapunov_steps=1000,
            lyapunov_starts=2,
            cluster_tolerance=0.4,
        )
        self.assertEqual(analysis.regime, "chaotic")
        self.assertGreater(analysis.lyapunov, 0.02)

    def test_lyapunov_is_finite(self):
        dynamics = CognitiveDynamics()
        value = estimate_largest_lyapunov(
            dynamics,
            BASELINE_PARAMETERS,
            dt=0.01,
            transient_steps=500,
            steps=300,
            seed=2,
        )
        self.assertTrue(np.isfinite(value))

    def test_nearest_cluster(self):
        dynamics = CognitiveDynamics()
        analysis = analyze_attractors(
            dynamics,
            BASELINE_PARAMETERS,
            n_starts=4,
            seed=3,
            dt=0.01,
            transient_steps=1500,
            lyapunov_steps=500,
            cluster_tolerance=0.4,
        )
        index, distance = nearest_cluster(analysis, analysis.cluster_centers[0])
        self.assertEqual(index, 0)
        self.assertAlmostEqual(distance, 0.0, places=8)


if __name__ == "__main__":
    unittest.main()
