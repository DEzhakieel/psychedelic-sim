import unittest

import numpy as np

from psychedelic_sim.coupling import COUPLING_MATRIX, process_targets
from psychedelic_sim.params import (
    BASELINE_PARAMETERS,
    PARAMETER_NAMES,
    PROCESS_NAMES,
)
from psychedelic_sim.profiles import get_profile


class TestCoupling(unittest.TestCase):
    def test_matrix_shape(self):
        self.assertEqual(
            COUPLING_MATRIX.shape,
            (len(PROCESS_NAMES), len(PARAMETER_NAMES)),
        )

    def test_noise_column_is_zero(self):
        column = PARAMETER_NAMES.index("N")
        self.assertFalse(np.any(COUPLING_MATRIX[:, column]))

    def test_neutral_parameters_produce_neutral_processes(self):
        processes = process_targets(BASELINE_PARAMETERS)
        self.assertTrue(np.allclose(processes, 0.5))

    def test_intense_direction(self):
        intense = get_profile("intense").as_array()
        processes = dict(zip(PROCESS_NAMES, process_targets(intense)))
        self.assertGreater(processes["S"], 0.5)
        self.assertGreater(processes["PE"], 0.5)
        self.assertLess(processes["SM"], 0.5)
        self.assertLess(processes["AT"], 0.5)
        self.assertGreater(processes["AF"], 0.5)
        self.assertLess(processes["RF"], 0.5)
        self.assertGreater(processes["EN"], 0.5)
        self.assertGreater(processes["GI"], 0.5)

    def test_temporal_integration_changes_processes(self):
        base = np.array([0.35, 0.35, 0.70, 0.35, 0.70, 0.70, 0.70, 0.70, 0.50, 0.0])
        low_t = base.copy()
        low_t[PARAMETER_NAMES.index("T")] = 0.20
        high_t = base.copy()
        high_t[PARAMETER_NAMES.index("T")] = 0.80
        low = dict(zip(PROCESS_NAMES, process_targets(low_t)))
        high = dict(zip(PROCESS_NAMES, process_targets(high_t)))
        self.assertGreater(low["PE"], high["PE"])
        self.assertGreater(low["EN"], high["EN"])
        self.assertLess(low["SM"], high["SM"])
        self.assertLess(low["GI"], high["GI"])


if __name__ == "__main__":
    unittest.main()
