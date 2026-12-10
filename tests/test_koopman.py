import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from psychedelic_sim.koopman import (
    KoopmanConfig,
    KoopmanMode,
    KoopmanSpectrum,
    build_observables,
    fit_koopman,
    format_koopman,
    plot_koopman,
    run_koopman,
)
from psychedelic_sim.params import BASELINE_PARAMETERS
from psychedelic_sim.reporting import write_koopman_json

C_INDEX = 3


def theta_at(c: float) -> np.ndarray:
    parameters = BASELINE_PARAMETERS.copy()
    parameters[C_INDEX] = c
    return parameters


def small_config() -> KoopmanConfig:
    return KoopmanConfig(
        grid=7,
        samples=700,
        radius=0.01,
        seed=0,
        test_fraction=0.3,
        mode_count=4,
    )


class TestBuildObservables(unittest.TestCase):
    def test_degree_one_is_identity(self):
        values = np.arange(24, dtype=float).reshape(3, 8) / 10.0
        observables = build_observables(values, 1)
        self.assertEqual(observables.shape, (3, 8))
        np.testing.assert_allclose(observables, values)

    def test_degree_two_layout(self):
        values = np.arange(16, dtype=float).reshape(2, 8) / 10.0
        observables = build_observables(values, 2)
        self.assertEqual(observables.shape, (2, 8 + 36))
        np.testing.assert_allclose(observables[:, :8], values)
        # The first quadratic column is y_0 * y_0.
        np.testing.assert_allclose(
            observables[:, 8], values[:, 0] * values[:, 0]
        )

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            build_observables(np.zeros((2, 3, 4)), 2)
        with self.assertRaises(ValueError):
            build_observables(np.zeros((2, 8)), 3)


class TestFitKoopman(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.unstable = fit_koopman(
            theta_at(0.45), samples=800, radius=0.01, seed=3
        )
        cls.stable = fit_koopman(
            theta_at(0.55), samples=800, radius=0.01, seed=3
        )
        cls.linear = fit_koopman(
            theta_at(0.45), degree=1, samples=800, radius=0.01, seed=3
        )

    def test_unstable_side_has_radius_above_one(self):
        self.assertGreater(self.unstable.spectral_radius, 1.0)
        self.assertGreater(self.unstable.growth_rate, 0.0)
        self.assertFalse(self.unstable.stable)

    def test_stable_side_has_radius_below_one(self):
        self.assertLess(self.stable.spectral_radius, 1.0)
        self.assertLess(self.stable.growth_rate, 0.0)
        self.assertTrue(self.stable.stable)

    def test_fundamental_operator_matches_jacobian(self):
        self.assertAlmostEqual(
            self.unstable.spectral_radius,
            self.unstable.jacobian_radius,
            delta=1e-4,
        )
        self.assertAlmostEqual(
            self.stable.spectral_radius,
            self.stable.jacobian_radius,
            delta=1e-4,
        )

    def test_destabilising_mode_is_wavenumber_two(self):
        self.assertEqual(self.unstable.modes[0].wavenumber, 2)
        self.assertEqual(self.stable.modes[0].wavenumber, 2)

    def test_degree_one_has_no_harmonics(self):
        self.assertAlmostEqual(
            self.linear.harmonic_radius, self.linear.spectral_radius
        )
        self.assertEqual(self.linear.n_observables, 8)

    def test_quadratic_dictionary_improves_holdout_error(self):
        self.assertLessEqual(
            self.unstable.extended_error, self.unstable.linear_error
        )
        self.assertEqual(self.unstable.n_observables, 44)

    def test_deterministic(self):
        again = fit_koopman(
            theta_at(0.45), samples=800, radius=0.01, seed=3
        )
        self.assertAlmostEqual(
            again.spectral_radius, self.unstable.spectral_radius
        )
        self.assertAlmostEqual(
            again.modes[0].eigenvalue, self.unstable.modes[0].eigenvalue
        )

    def test_modes_sorted_by_modulus(self):
        moduli = [mode.modulus for mode in self.unstable.modes]
        self.assertEqual(moduli, sorted(moduli, reverse=True))

    def test_mode_round_trip(self):
        payload = self.unstable.modes[0].to_dict()
        self.assertEqual(payload["wavenumber"], 2)
        self.assertEqual(len(payload["shape"]), 8)
        self.assertEqual(len(payload["spatial_power"]), 8)
        self.assertEqual(payload["eigenvalue"][0].__class__, float)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            fit_koopman(theta_at(0.45), degree=3)
        with self.assertRaises(ValueError):
            fit_koopman(theta_at(0.45), radius=0.0)
        with self.assertRaises(ValueError):
            fit_koopman(theta_at(0.45), samples=5)
        with self.assertRaises(ValueError):
            fit_koopman(theta_at(0.45), dt=0.0)
        with self.assertRaises(ValueError):
            fit_koopman(theta_at(0.45), test_fraction=1.0)
        with self.assertRaises(ValueError):
            fit_koopman(theta_at(0.45), rcond=0.0)
        with self.assertRaises(ValueError):
            fit_koopman(theta_at(0.45), mode_count=0)
        with self.assertRaises(ValueError):
            fit_koopman(np.zeros(3))


class TestRunKoopman(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_koopman(small_config())

    def test_spectrum_count(self):
        self.assertEqual(len(self.result.spectra), 7)
        self.assertEqual(len(self.result.spectra[0].eigenvalues), 8)
        self.assertEqual(len(self.result.spectra[0].modes), 4)

    def test_transition_matches_jacobian(self):
        self.assertIsNotNone(self.result.cstar)
        self.assertIsNotNone(self.result.reference_cstar)
        self.assertAlmostEqual(
            self.result.cstar, self.result.reference_cstar, delta=0.01
        )
        self.assertEqual(self.result.dominant_wavenumber, 2)

    def test_growth_rate_changes_sign(self):
        growth = [spectrum.growth_rate for spectrum in self.result.spectra]
        self.assertGreater(growth[0], 0.0)
        self.assertLess(growth[-1], 0.0)

    def test_format_contains_sections(self):
        text = format_koopman(self.result)
        for heading in (
            "Koopman / EDMD analysis",
            "Fundamental spectrum",
            "Transition",
            "Leading fundamental modes",
            "Approximation quality",
            "Reading",
        ):
            self.assertIn(heading, text)

    def test_json_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_koopman_json(self.result, Path(tmp) / "koopman")
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["spectra"]), 7)
            self.assertIsNotNone(payload["cstar"])
            self.assertEqual(payload["dominant_wavenumber"], 2)
            self.assertEqual(len(payload["spectra"][0]["eigenvalues"]), 8)
            self.assertEqual(len(payload["spectra"][0]["modes"]), 4)

    def test_plot_writes_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_koopman(self.result, Path(tmp) / "koopman.png")
            self.assertTrue(path.exists())
            self.assertEqual(path.suffix, ".png")


class TestKoopmanConfigValidation(unittest.TestCase):
    def test_invalid_configs(self):
        with self.assertRaises(ValueError):
            KoopmanConfig(low=0.6, high=0.4)
        with self.assertRaises(ValueError):
            KoopmanConfig(grid=2)
        with self.assertRaises(ValueError):
            KoopmanConfig(degree=3)
        with self.assertRaises(ValueError):
            KoopmanConfig(radius=0.0)
        with self.assertRaises(ValueError):
            KoopmanConfig(samples=10)
        with self.assertRaises(ValueError):
            KoopmanConfig(dt=0.0)
        with self.assertRaises(ValueError):
            KoopmanConfig(test_fraction=1.0)
        with self.assertRaises(ValueError):
            KoopmanConfig(rcond=0.0)
        with self.assertRaises(ValueError):
            KoopmanConfig(mode_count=0)
        with self.assertRaises(ValueError):
            KoopmanConfig(base_params=(0.5, 0.5))
        with self.assertRaises(ValueError):
            KoopmanConfig(base_params=(1.2,) + (0.5,) * 9)
        with self.assertRaises(ValueError):
            KoopmanConfig(cstar_low=0.6, cstar_high=0.4)
        with self.assertRaises(ValueError):
            KoopmanConfig(cstar_samples=4)

    def test_c_values(self):
        config = KoopmanConfig(low=0.4, high=0.6, grid=5)
        values = config.c_values
        self.assertEqual(len(values), 5)
        self.assertAlmostEqual(values[0], 0.4)
        self.assertAlmostEqual(values[-1], 0.6)
        self.assertAlmostEqual(values[2], 0.5)


class TestKoopmanStructures(unittest.TestCase):
    def test_mode_to_dict(self):
        mode = KoopmanMode(
            eigenvalue=1.0 + 0.1j,
            modulus=1.005,
            growth_rate=0.5,
            frequency=0.1,
            period=62.8,
            damping_time=None,
            wavenumber=2,
            shape=(1.0 + 0.0j,) * 8,
            spatial_power=(0.1,) * 8,
        )
        payload = mode.to_dict()
        self.assertEqual(payload["eigenvalue"], [1.0, 0.1])
        self.assertIsNone(payload["damping_time"])
        self.assertEqual(payload["wavenumber"], 2)

    def test_spectrum_helpers(self):
        mode = KoopmanMode(
            1.0,
            1.0,
            0.0,
            0.0,
            None,
            None,
            2,
            (1.0,) * 8,
            (0.1,) * 8,
        )
        spectrum = KoopmanSpectrum(
            c=0.5,
            eigenvalues=(1.0,),
            modes=(mode,),
            spectral_radius=0.99,
            growth_rate=-1.0,
            jacobian_radius=0.99,
            harmonic_radius=0.98,
            harmonic_eigenvalues=(0.98,),
            linear_error=1e-4,
            extended_error=1e-5,
            n_observables=44,
            rank=44,
        )
        self.assertTrue(spectrum.stable)
        self.assertAlmostEqual(spectrum.growth_margin, np.log(0.99))
        self.assertEqual(spectrum.to_dict()["C"], 0.5)


if __name__ == "__main__":
    unittest.main()
