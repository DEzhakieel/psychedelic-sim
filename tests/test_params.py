import unittest

import numpy as np

from psychedelic_sim.params import BASELINE_PARAMETERS, PARAMETER_NAMES, ParameterTarget
from psychedelic_sim.profiles import PROFILES, get_profile


class TestParameters(unittest.TestCase):
    def test_axis_order_is_exact(self):
        self.assertEqual(PARAMETER_NAMES, ("P", "E", "R", "C", "A", "S", "G", "M", "T", "N"))

    def test_baseline_is_neutral(self):
        target = ParameterTarget()
        self.assertTrue(np.allclose(target.as_array(), BASELINE_PARAMETERS))
        self.assertEqual(tuple(target.as_dict()), PARAMETER_NAMES)
        self.assertEqual(target.N, 0.0)
        self.assertTrue(np.allclose(BASELINE_PARAMETERS[:9], 0.5))

    def test_overrides_are_merged(self):
        target = get_profile("mild").with_overrides({"P": 0.2, "E": None})
        self.assertAlmostEqual(target.P, 0.2)
        self.assertAlmostEqual(target.E, PROFILES["mild"].E)

    def test_invalid_values_are_rejected(self):
        with self.assertRaises(ValueError):
            ParameterTarget(P=1.1)
        with self.assertRaises(ValueError):
            ParameterTarget(N=-0.1)
        with self.assertRaises(KeyError):
            ParameterTarget().with_overrides({"Z": 0.5})

    def test_profiles_are_in_bounds(self):
        for profile in PROFILES.values():
            values = profile.as_array()
            self.assertEqual(values.shape, (len(PARAMETER_NAMES),))
            self.assertTrue(np.all(values >= 0.0))
            self.assertTrue(np.all(values <= 1.0))


if __name__ == "__main__":
    unittest.main()
