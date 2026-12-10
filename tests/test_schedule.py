import unittest

import numpy as np

from psychedelic_sim.params import PARAMETER_NAMES, ParameterTarget
from psychedelic_sim.profiles import get_profile
from psychedelic_sim.schedule import ThetaSchedule, build_roundtrip_schedule


class TestSchedule(unittest.TestCase):
    def test_roundtrip_endpoints(self):
        schedule = build_roundtrip_schedule(
            get_profile("baseline"),
            get_profile("intense"),
            settle_alpha=0.45,
        )
        start = schedule.at(0.0)
        peak = schedule.at(0.5)
        settle = schedule.at(1.0)
        self.assertTrue(np.allclose(start, get_profile("baseline").as_array()))
        self.assertTrue(np.allclose(peak, get_profile("intense").as_array()))
        expected = start + 0.45 * (peak - start)
        self.assertTrue(np.allclose(settle, expected))

    def test_interpolation_is_gradual(self):
        schedule = build_roundtrip_schedule(
            ParameterTarget(),
            get_profile("intense"),
        )
        early = schedule.at(0.20)
        later = schedule.at(0.40)
        e_index = PARAMETER_NAMES.index("E")
        p_index = PARAMETER_NAMES.index("P")
        self.assertLess(early[e_index], later[e_index])
        self.assertGreater(early[p_index], later[p_index])

    def test_schedule_validation(self):
        with self.assertRaises(ValueError):
            ThetaSchedule(
                fractions=(0.1, 1.0),
                thetas=((0.5,) * 10, (0.5,) * 10),
            )
        with self.assertRaises(ValueError):
            ThetaSchedule(
                fractions=(0.0, 1.0),
                thetas=((1.5,) * 10, (0.5,) * 10),
            )


if __name__ == "__main__":
    unittest.main()
