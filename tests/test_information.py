import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psychedelic_sim.information import (
    InformationConfig,
    analyze_information_point,
    best_contiguous_modularity,
    conditional_mutual_information,
    entropy_rate,
    format_information,
    integration_segregation_balance,
    lagged_mutual_information_matrix,
    local_global_means,
    mean_offdiag,
    mutual_information,
    mutual_information_matrix,
    participation_coefficients,
    plot_information,
    quantize,
    ring_distance,
    run_information,
    total_correlation,
    transfer_entropy_matrix,
)
from psychedelic_sim.reporting import write_information_json


class TestEntropyPrimitives(unittest.TestCase):
    def test_quantize_constant(self):
        codes = quantize(np.ones(20), 8)
        self.assertTrue(np.all(codes == 0))

    def test_quantize_range(self):
        codes = quantize(np.linspace(0, 1, 100), 8)
        self.assertGreaterEqual(codes.min(), 0)
        self.assertLessEqual(codes.max(), 7)

    def test_mutual_information_independent_vs_dependent(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=2000)
        y = rng.normal(size=2000)
        z = x + rng.normal(scale=0.1, size=2000)
        self.assertLess(mutual_information(x, y), 0.1)
        self.assertGreater(mutual_information(x, z), 1.0)

    def test_conditional_mutual_information(self):
        rng = np.random.default_rng(1)
        z = rng.normal(size=3000)
        x = z + rng.normal(scale=0.1, size=3000)
        y = z + rng.normal(scale=0.1, size=3000)
        # x and y share info, but mostly through z
        cmi = conditional_mutual_information(x, y, z, bins=6)
        mi_xy = mutual_information(x, y, bins=6)
        self.assertLess(cmi, mi_xy)

    def test_entropy_rate(self):
        rng = np.random.default_rng(2)
        noise = rng.normal(size=2000)
        predictable = np.linspace(0, 1, 2000)
        self.assertGreater(entropy_rate(noise, bins=8), entropy_rate(predictable, bins=8))


class TestMatrices(unittest.TestCase):
    def test_mi_matrix_shape_and_symmetry(self):
        rng = np.random.default_rng(0)
        data = rng.normal(size=(500, 4))
        matrix = mutual_information_matrix(data, bins=6)
        self.assertEqual(matrix.shape, (4, 4))
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-10)
        self.assertTrue(np.all(np.diag(matrix) > 0))

    def test_transfer_entropy_matrix_shape(self):
        rng = np.random.default_rng(0)
        past = rng.normal(size=(600, 3))
        future = past + rng.normal(scale=0.5, size=(600, 3))
        te = transfer_entropy_matrix(past, future, bins=6)
        self.assertEqual(te.shape, (3, 3))
        self.assertTrue(np.all(np.diag(te) == 0.0))
        self.assertTrue(np.all(te >= 0.0))

    def test_directed_lagged_mi_shape(self):
        rng = np.random.default_rng(0)
        past = rng.normal(size=(400, 4))
        future = rng.normal(size=(400, 4))
        matrix = lagged_mutual_information_matrix(past, future, bins=6)
        self.assertEqual(matrix.shape, (4, 4))


class TestGraphMetrics(unittest.TestCase):
    def test_ring_distance(self):
        self.assertEqual(ring_distance(0, 1, 8), 1)
        self.assertEqual(ring_distance(0, 4, 8), 4)
        self.assertEqual(ring_distance(7, 0, 8), 1)

    def test_local_global_means(self):
        matrix = np.arange(64, dtype=float).reshape(8, 8)
        matrix = (matrix + matrix.T) / 2
        local, glob = local_global_means(matrix, local_max_distance=1)
        self.assertGreater(glob, 0.0)
        self.assertGreater(local, 0.0)

    def test_modularity_and_participation(self):
        # two-block matrix
        matrix = np.zeros((8, 8))
        for i in range(4):
            for j in range(4):
                if i != j:
                    matrix[i, j] = 1.0
        for i in range(4, 8):
            for j in range(4, 8):
                if i != j:
                    matrix[i, j] = 1.0
        q, communities = best_contiguous_modularity(matrix)
        self.assertGreater(q, 0.0)
        coeffs = participation_coefficients(matrix, communities)
        self.assertEqual(coeffs.shape, (8,))
        self.assertTrue(np.all(coeffs >= 0.0))
        self.assertTrue(np.all(coeffs <= 1.0))

    def test_balance(self):
        self.assertAlmostEqual(integration_segregation_balance(1.0, 1.0), 0.0)
        self.assertGreater(integration_segregation_balance(1.0, 2.0), 0.0)
        self.assertLess(integration_segregation_balance(2.0, 1.0), 0.0)

    def test_total_correlation_independent(self):
        rng = np.random.default_rng(0)
        data = rng.normal(size=(2000, 3))
        tc = total_correlation(data, bins=6)
        self.assertLess(tc, 0.2)

    def test_mean_offdiag(self):
        matrix = np.eye(3)
        self.assertAlmostEqual(mean_offdiag(matrix), 0.0)


class TestRunInformation(unittest.TestCase):
    def test_small_run(self):
        config = InformationConfig(
            grid=3, sample_steps=200, settle_steps=400, seed=0, e_level=0.50
        )
        result = run_information(config)
        self.assertEqual(len(result.points), 3)
        point = result.points[0]
        self.assertTrue(np.isfinite(point.mean_mi))
        self.assertTrue(np.isfinite(point.mean_transfer_entropy))
        self.assertTrue(np.isfinite(point.mean_entropy_rate))
        self.assertEqual(len(point.mi_matrix), 8)
        self.assertEqual(len(point.te_matrix), 8)

    def test_format_and_json_and_plot(self):
        config = InformationConfig(
            grid=3, sample_steps=200, settle_steps=400, seed=0, e_level=0.50
        )
        result = run_information(config)
        text = format_information(result)
        for heading in ("Information-theoretic analysis", "Design", "Information flow", "Reading"):
            self.assertIn(heading, text)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_information_json(result, Path(tmp) / "info")
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["points"]), 3)
            fig = plot_information(result, Path(tmp) / "info.png")
            self.assertTrue(fig.exists())

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            InformationConfig(grid=2)
        with self.assertRaises(ValueError):
            InformationConfig(bins=1)
        with self.assertRaises(ValueError):
            InformationConfig(sample_steps=10)
        with self.assertRaises(ValueError):
            InformationConfig(e_level=2.0)


if __name__ == "__main__":
    unittest.main()
