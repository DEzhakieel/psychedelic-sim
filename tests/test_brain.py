import unittest

import psychedelic_sim
from psychedelic_sim.brain import (
    C_UP_DRUGS,
    PAPER_ORDER,
    PAPER_TO_PROFILE,
    format_brain,
    run_brain,
)


class TestBrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_brain()

    def test_paper_order(self):
        self.assertEqual(
            PAPER_ORDER,
            ("dmt", "lsd", "psilocybin", "mescaline", "ayahuasca"),
        )

    def test_paper_to_profile_mapping(self):
        self.assertEqual(PAPER_TO_PROFILE["psilocybin"], "psilocybin")
        self.assertEqual(PAPER_TO_PROFILE["lsd"], "lsd")
        self.assertEqual(PAPER_TO_PROFILE["dmt"], "dmt")
        self.assertEqual(PAPER_TO_PROFILE["mescaline"], "mescaline")
        self.assertEqual(PAPER_TO_PROFILE["ayahuasca"], "ayahuasca")

    def test_five_drugs(self):
        self.assertEqual(len(self.result.drugs), 5)

    def test_drug_metadata_from_paper(self):
        by_name = {drug.paper_drug: drug for drug in self.result.drugs}
        self.assertEqual(by_name["dmt"].datasets, 1)
        self.assertEqual(by_name["dmt"].connectomes, 16)
        self.assertEqual(by_name["ayahuasca"].datasets, 1)
        self.assertEqual(by_name["ayahuasca"].connectomes, 9)
        self.assertIn("idiosyncratic", by_name["ayahuasca"].summary)

    def test_c_direction_matches_paper_claims(self):
        for drug in self.result.drugs:
            expected_up = drug.paper_drug in C_UP_DRUGS
            self.assertEqual(drug.c_direction, "up" if expected_up else "down")
            self.assertTrue(drug.c_direction_matches)

    def test_c_ordering_matches_paper_ordering(self):
        couplings = [drug.info.c for drug in self.result.drugs]
        self.assertTrue(self.result.c_order_ok)
        for upper, lower in zip(couplings, couplings[1:]):
            self.assertGreaterEqual(upper, lower)

    def test_info_metrics_available(self):
        for drug in self.result.drugs:
            info = drug.info
            self.assertGreaterEqual(info.mean_mi, 0.0)
            self.assertGreaterEqual(info.local_mi, 0.0)
            self.assertGreaterEqual(info.global_mi, 0.0)
            self.assertGreaterEqual(info.mean_transfer_entropy, 0.0)
            self.assertGreaterEqual(info.mean_entropy_rate, 0.0)

    def test_format_contains_sections(self):
        text = format_brain(self.result)
        self.assertIn("Brain-data cross-check", text)
        self.assertIn("Direction checks", text)
        self.assertIn("Per-drug information metrics", text)
        self.assertIn("Axes behind each profile", text)
        for drug in self.result.drugs:
            self.assertIn(drug.profile_name, text)

    def test_version(self):
        self.assertEqual(psychedelic_sim.__version__, "0.13.0")


if __name__ == "__main__":
    unittest.main()
