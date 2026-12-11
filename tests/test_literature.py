import unittest

from psychedelic_sim.literature import (
    DRUG_CLASSES,
    PAPER_DOI,
    PAPER_SHORT,
    format_literature,
    load_datasets,
    load_findings,
    total_unique_participants,
)
from psychedelic_sim.profiles import (
    DRUG_PROFILES,
    PHENOMENOLOGY,
    PHENOMENOLOGY_PROFILES,
    PROFILES,
    format_phenomenology,
)

EXPECTED_STATES = {
    "baseline",
    "lsd",
    "psilocybin",
    "dmt",
    "mescaline",
    "salvia",
    "ketamine",
    "mdma",
    "dream",
    "meditative",
    "mania",
    "ocd",
    "flow",
}


class TestLiterature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = load_datasets()
        cls.findings = load_findings()

    def test_table1_has_eleven_datasets(self):
        self.assertEqual(len(self.datasets), 11)

    def test_table1_totals(self):
        self.assertEqual(total_unique_participants(), 273)
        self.assertEqual(self.findings["samples"]["table1_connectomes"], 560)
        self.assertEqual(self.findings["samples"]["datasets"], 11)

    def test_all_five_drug_classes_are_covered(self):
        labels = {drug.lower() for dataset in self.datasets for drug in dataset.drugs}
        self.assertEqual({name.lower() for name in DRUG_CLASSES}, labels)

    def test_citation_metadata(self):
        self.assertEqual(PAPER_DOI, "10.1038/s41591-026-04287-9")
        self.assertIn("2026", PAPER_SHORT)
        self.assertIn("Girn", PAPER_SHORT)

    def test_core_signature_is_present(self):
        signature = self.findings["core_signature"]
        self.assertIn("transmodal", signature["between_network"])
        self.assertIn("reductions", signature["within_network"])
        self.assertIn("caudate", signature["subcortical"])
        self.assertEqual(
            len(self.findings["robust_between_network_increases_without_gsr"]), 9
        )

    def test_format_literature(self):
        text = format_literature()
        self.assertIn("Girn", text)
        self.assertIn("11 datasets", text)
        self.assertIn("273", text)
        self.assertIn("CAU-VISA", text)
        self.assertIn("ten abstract control axes", text)

    def test_phenomenology_map_is_complete(self):
        self.assertEqual(set(PHENOMENOLOGY), EXPECTED_STATES | {"ayahuasca"})
        self.assertEqual(set(PHENOMENOLOGY_PROFILES), EXPECTED_STATES - {"baseline"})
        self.assertEqual(len(PHENOMENOLOGY_PROFILES), 12)

    def test_format_phenomenology_lists_states_and_axes(self):
        text = format_phenomenology()
        for state in EXPECTED_STATES:
            self.assertIn(state, text)
        self.assertIn("P E R C A S G M T N", text)
        self.assertIn("deterministic -> stochastic", text)

    def test_drug_profiles_follow_reported_ordering(self):
        self.assertEqual(len(DRUG_PROFILES), 5)
        self.assertTrue(set(DRUG_PROFILES).issubset(PROFILES))
        # DMT showed the largest network response and is the strongest
        # perturbation on the axes that carry the paper's core signature.
        self.assertEqual(
            max(DRUG_PROFILES, key=lambda name: DRUG_PROFILES[name].E), "dmt"
        )
        self.assertEqual(
            max(DRUG_PROFILES, key=lambda name: DRUG_PROFILES[name].C), "dmt"
        )
        self.assertEqual(
            min(DRUG_PROFILES, key=lambda name: DRUG_PROFILES[name].G), "dmt"
        )
        # Ayahuasca is the idiosyncratic case with reduced between-network
        # coupling, unlike the other drug profiles.
        self.assertLess(DRUG_PROFILES["ayahuasca"].C, 0.5)
        for name, profile in DRUG_PROFILES.items():
            if name != "ayahuasca":
                self.assertGreater(profile.C, 0.5)

    def test_unmeasured_axes_are_marked_as_phenomenological(self):
        bridge = self.findings["interpretive_bridge_to_model"]
        self.assertIn("C", bridge)
        self.assertIn("A_E_S_G_M_T_N", bridge)
        self.assertIn("ten abstract control axes", bridge["caveat"])

    def test_eeg_sources_loaded(self):
        from psychedelic_sim.literature import load_eeg_sources

        sources = load_eeg_sources()
        self.assertEqual(len(sources), 6)
        names = {source["name"] for source in sources}
        self.assertIn("PsiConnect", names)
        self.assertIn("Acute Biphasic Effects of Ayahuasca", names)
        for source in sources:
            self.assertIn("url", source)
            self.assertIn("drugs", source)


if __name__ == "__main__":
    unittest.main()
