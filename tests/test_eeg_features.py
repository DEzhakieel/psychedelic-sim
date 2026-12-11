import unittest

import numpy as np

from psychedelic_sim.eeg_features import (
    FEATURE_NAMES,
    baseline_parameters,
    imaginary_coherence_matrix,
    lz76,
    normalized_lz,
    region_for_channel,
    simulator_features,
    spectral_shape,
    timeseries_features,
    within_between_coherence,
    within_between_coherence_by_distance,
)
from psychedelic_sim.params import PARAMETER_NAMES


class TestSpectralShape(unittest.TestCase):
    def test_flat_spectrum_has_high_entropy_and_flatness(self):
        freqs = np.arange(1.0, 129.0)
        power = np.ones_like(freqs)
        features = spectral_shape(freqs, power)
        self.assertGreater(features.get("spectral_entropy"), 0.99)
        self.assertGreater(features.get("spectral_flatness"), 0.99)
        self.assertAlmostEqual(features.get("aperiodic_exponent"), 0.0, places=6)

    def test_peaked_spectrum_has_low_entropy_and_flatness(self):
        freqs = np.arange(1.0, 129.0)
        power = np.ones_like(freqs)
        power[10] = 1e6
        features = spectral_shape(freqs, power)
        self.assertLess(features.get("spectral_entropy"), 0.5)
        self.assertLess(features.get("spectral_flatness"), 0.01)

    def test_one_over_f_squared_has_exponent_two(self):
        freqs = np.geomspace(1.0, 45.0, 90)
        features = spectral_shape(freqs, freqs**-2.0)
        self.assertAlmostEqual(features.get("aperiodic_exponent"), 2.0, places=3)

    def test_invalid_input_is_empty(self):
        self.assertEqual(spectral_shape(np.array([]), np.array([])).available(), {})
        self.assertEqual(
            spectral_shape(np.arange(4.0), np.zeros(4)).available(), {}
        )


class TestComplexity(unittest.TestCase):
    def test_lz76_small_sequences(self):
        self.assertEqual(lz76([0, 1]), 2)
        self.assertEqual(lz76([0, 1, 0]), 3)
        self.assertEqual(lz76([]), 0)

    def test_constant_sequence_is_simpler_than_random(self):
        constant = normalized_lz(np.zeros(2000, dtype=int))
        rng = np.random.default_rng(7)
        random = normalized_lz(rng.integers(0, 2, 2000))
        self.assertLess(constant, 0.1)
        self.assertGreater(random, 0.8)
        self.assertLessEqual(random, 1.0)


class TestCoherence(unittest.TestCase):
    def test_quadrature_signals_are_imaginary_coherent(self):
        fs = 200.0
        times = np.arange(0.0, 20.0, 1.0 / fs)
        sine = np.sin(2.0 * np.pi * 8.0 * times)
        cosine = np.cos(2.0 * np.pi * 8.0 * times)
        coherence = imaginary_coherence_matrix(np.column_stack([sine, cosine]))
        self.assertGreater(coherence[0, 1], 0.9)
        self.assertEqual(coherence[0, 0], 1.0)

    def test_identical_signals_have_no_imaginary_coherence(self):
        fs = 200.0
        times = np.arange(0.0, 20.0, 1.0 / fs)
        signal = np.sin(2.0 * np.pi * 8.0 * times)
        coherence = imaginary_coherence_matrix(np.column_stack([signal, signal]))
        self.assertLess(coherence[0, 1], 0.01)

    def test_region_ratio(self):
        coherence = np.ones((4, 4), dtype=float)
        regions = ["frontal", "frontal", "occipital", "occipital"]
        self.assertAlmostEqual(
            within_between_coherence(coherence, regions), 1.0, places=6
        )
        coherence[0, 1] = 3.0
        self.assertGreater(within_between_coherence(coherence, regions), 1.0)

    def test_ring_ratio(self):
        coherence = np.ones((4, 4), dtype=float)
        np.fill_diagonal(coherence, 1.0)
        coherence[0, 1] = coherence[1, 0] = 2.0
        ratio = within_between_coherence_by_distance(coherence, distance=1)
        self.assertGreater(ratio, 1.0)


class TestRegions(unittest.TestCase):
    def test_channel_names(self):
        cases = {
            "Fp1": "frontal",
            "AF7": "frontal",
            "FC5": "central",
            "C3": "central",
            "CPz": "central",
            "T7": "temporal",
            "FT9": "temporal",
            "Pz": "parietal",
            "PO8": "occipital",
            "O1": "occipital",
            "EEG F3": "frontal",
        }
        for name, region in cases.items():
            self.assertEqual(region_for_channel(name), region)


class TestTimeseriesFeatures(unittest.TestCase):
    def test_noise_and_sine_differ(self):
        rng = np.random.default_rng(3)
        noise = rng.normal(size=(4000, 3))
        noise_features = timeseries_features(noise, 250.0)
        times = np.arange(4000) / 250.0
        sine = np.sin(2.0 * np.pi * 10.0 * times)[:, None]
        sine_features = timeseries_features(sine, 250.0)
        self.assertGreater(
            noise_features.get("spectral_entropy"),
            sine_features.get("spectral_entropy"),
        )
        self.assertGreater(
            noise_features.get("spectral_flatness"),
            sine_features.get("spectral_flatness"),
        )
        for name in FEATURE_NAMES:
            if name in {"within_between_ratio"}:
                continue
            self.assertIsNotNone(noise_features.get(name), name)

    def test_regions_enable_within_between_ratio(self):
        rng = np.random.default_rng(4)
        noise = rng.normal(size=(2000, 4))
        features = timeseries_features(
            noise,
            250.0,
            regions=["frontal", "frontal", "occipital", "occipital"],
        )
        self.assertIsNotNone(features.get("within_between_ratio"))

    def test_rejects_tiny_input(self):
        with self.assertRaises(ValueError):
            timeseries_features(np.zeros((8, 2)), 250.0)


class TestSimulatorFeatures(unittest.TestCase):
    def test_baseline_noise(self):
        theta = baseline_parameters()
        index = PARAMETER_NAMES.index("N")
        self.assertAlmostEqual(theta[index], 0.15)

    def test_simulator_observables(self):
        features = simulator_features(
            baseline_parameters(),
            seed=11,
            settle_steps=600,
            sample_steps=800,
        )
        for name in FEATURE_NAMES:
            value = features.get(name)
            self.assertIsNotNone(value, name)
            self.assertGreaterEqual(value, 0.0, name)


if __name__ == "__main__":
    unittest.main()
