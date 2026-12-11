import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from psychedelic_sim.eeg_features import FEATURE_NAMES
from psychedelic_sim.fitting import (
    EmpiricalEffect,
    FitConfig,
    empirical_effects_from_rows,
    fit_profiles,
    format_fit,
    load_feature_rows,
    plot_fit,
    write_fit_json,
)
from psychedelic_sim.params import PARAMETER_NAMES


def _row(**overrides) -> dict:
    row = {
        "dataset": "test",
        "drug": "psilocybin",
        "subject": "sub-1",
        "condition": "placebo",
    }
    for name in FEATURE_NAMES:
        row[name] = ""
    row.update(overrides)
    return row


class TestFeatureTable(unittest.TestCase):
    def _write(self, rows, path: Path) -> Path:
        fieldnames = ["dataset", "drug", "subject", "condition", *FEATURE_NAMES]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({name: row.get(name, "") for name in fieldnames})
        return path

    def test_load_feature_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.csv"
            self._write(
                [_row(spectral_flatness="0.25", lz_complexity="not-a-number")],
                path,
            )
            rows = load_feature_rows(path)
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0]["spectral_flatness"], 0.25)
            self.assertIsNone(rows[0]["lz_complexity"])

    def test_missing_required_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.csv"
            path.write_text("dataset,drug\nx,y\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_feature_rows(path)

    def test_empirical_effects(self):
        rows = []
        placebo_values = [0.40, 0.45, 0.50, 0.55]
        for index, placebo in enumerate(placebo_values):
            subject = f"sub-{index}"
            rows.append(
                _row(subject=subject, condition="placebo", spectral_flatness=str(placebo))
            )
            rows.append(
                _row(
                    subject=subject,
                    condition="drug",
                    spectral_flatness=str(placebo + 0.10),
                )
            )
        effects = empirical_effects_from_rows(rows, min_subjects=3)
        effect = effects["psilocybin"]
        self.assertEqual(effect.n_subjects, 4)
        self.assertGreater(effect.features["spectral_flatness"], 0.0)
        self.assertAlmostEqual(
            effect.diagnostics["spectral_flatness"]["mean_delta"], 0.10
        )

    def test_min_subjects_filters_drug(self):
        rows = [
            _row(subject="sub-1", condition="placebo", spectral_flatness="0.5"),
            _row(subject="sub-1", condition="drug", spectral_flatness="0.6"),
            _row(subject="sub-2", condition="placebo", spectral_flatness="0.5"),
            _row(subject="sub-2", condition="drug", spectral_flatness="0.6"),
        ]
        self.assertEqual(empirical_effects_from_rows(rows, min_subjects=3), {})


class TestFitConfig(unittest.TestCase):
    def test_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            FitConfig(sample_steps=10)
        with self.assertRaises(ValueError):
            FitConfig(n_design=1)
        with self.assertRaises(ValueError):
            FitConfig(design_low=0.8, design_high=0.2)
        with self.assertRaises(ValueError):
            FitConfig(maxfev=0)


class TestFit(unittest.TestCase):
    def _effect(self) -> EmpiricalEffect:
        return EmpiricalEffect(
            drug="psilocybin",
            features={"spectral_flatness": -0.8},
            n_subjects=4,
            datasets=("test",),
            diagnostics={},
        )

    def _config(self) -> FitConfig:
        return FitConfig(
            settle_steps=200,
            sample_steps=250,
            n_baseline=2,
            n_design=2,
            n_candidate=1,
            maxiter=1,
            maxfev=2,
            regularization=0.1,
        )

    def test_fit_profiles(self):
        result = fit_profiles(
            [self._effect()], config=self._config(), input_path="synthetic"
        )
        self.assertEqual(len(result.drugs), 1)
        drug = result.drugs[0]
        self.assertEqual(drug.drug, "psilocybin")
        self.assertEqual(drug.identified_axes, ("N",))
        self.assertEqual(set(drug.fitted), set(PARAMETER_NAMES))
        self.assertTrue(math.isfinite(drug.objective))
        self.assertTrue(math.isfinite(drug.correlation))
        self.assertGreaterEqual(drug.correlation, -1.0)
        self.assertLessEqual(drug.correlation, 1.0)
        self.assertIn("psilocybin", format_fit(result))

    def test_artifacts(self):
        result = fit_profiles([self._effect()], config=self._config())
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            json_path = write_fit_json(result, directory_path / "fit.json")
            plot_path = plot_fit(result, directory_path / "fit.png")
            self.assertTrue(json_path.exists())
            self.assertTrue(plot_path.exists())
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["drugs"][0]["drug"], "psilocybin")
            self.assertIn("empirical_z", payload["drugs"][0])
            self.assertIn("correlation", payload["drugs"][0])


if __name__ == "__main__":
    unittest.main()
