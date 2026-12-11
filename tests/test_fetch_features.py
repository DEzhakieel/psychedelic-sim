import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "fetch_features", ROOT / "scripts" / "fetch_features.py"
)
assert SPEC is not None and SPEC.loader is not None
fetch_features = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch_features)

EVENTS = """onset\tduration\ttrial_type\tvalue\tsample
0.0\t0.002\tNew Segment/\t4\t0
3.478\t0.002\tVideo/V  1\t6\t1739
303.532\t0.002\tVideo/V  1\t6\t151766
304.482\t0.002\tResting_state/R  1\t5\t152241
604.468\t0.002\tResting_state/R  1\t5\t302234
"""


class TestRestingWindow(unittest.TestCase):
    def test_selects_marked_resting_block(self):
        window = fetch_features.resting_window_from_events(EVENTS)
        self.assertIsNotNone(window)
        self.assertAlmostEqual(window[0], 324.482)
        self.assertAlmostEqual(window[1], 584.468)

    def test_longest_pair_wins(self):
        events = (
            "onset\ttrial_type\n"
            "10\tResting_state\n"
            "50\tResting_state\n"
            "100\tResting_state\n"
            "400\tResting_state\n"
            "500\tResting_state\n"
        )
        window = fetch_features.resting_window_from_events(events)
        self.assertAlmostEqual(window[0], 120.0)
        self.assertAlmostEqual(window[1], 380.0)

    def test_caps_window(self):
        events = (
            "onset\ttrial_type\n"
            "0\tResting_state\n"
            "600\tResting_state\n"
        )
        window = fetch_features.resting_window_from_events(events)
        self.assertAlmostEqual(window[1] - window[0], 260.0)

    def test_no_markers(self):
        events = "onset\ttrial_type\n3\tVideo\n303\tVideo\n"
        self.assertIsNone(fetch_features.resting_window_from_events(events))

    def test_unpaired_marker_is_rejected(self):
        events = "onset\ttrial_type\n300\tResting_state\n"
        self.assertIsNone(fetch_features.resting_window_from_events(events))

    def test_interrupted_block_is_rejected(self):
        events = (
            "onset\ttrial_type\n"
            "297.8\tResting_state/R  1\n"
            "298.95\tGuided_meditation/G  1\n"
            "366.936\tResting_state/R  1\n"
            "368.286\tGuided_meditation/G  1\n"
        )
        self.assertIsNone(fetch_features.resting_window_from_events(events))

    def test_missing_columns(self):
        events = "onset\tvalue\n0\t1\n"
        self.assertIsNone(fetch_features.resting_window_from_events(events))


if __name__ == "__main__":
    unittest.main()
