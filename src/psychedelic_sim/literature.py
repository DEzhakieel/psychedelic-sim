"""Empirical grounding from the psychedelic rsfMRI mega-analysis.

The data in this module are extracted from:

    Girn, M., Doss, M. K., Roseman, L. et al. An international mega-analysis
    of psychedelic drug effects on brain circuit function. Nature Medicine 32,
    1543-1554 (2026). https://doi.org/10.1038/s41591-026-04287-9

The simulator itself remains an abstract toy model. The mega-analysis informs
the qualitative direction of the parameter mapping and the ordering of the
literature-inspired drug profiles, not the numerical vector field.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

PAPER_TITLE = (
    "An international mega-analysis of psychedelic drug effects on brain "
    "circuit function"
)
PAPER_JOURNAL = "Nature Medicine"
PAPER_VOLUME = 32
PAPER_PAGES = "1543-1554"
PAPER_YEAR = 2026
PAPER_DOI = "10.1038/s41591-026-04287-9"
PAPER_DOI_URL = f"https://doi.org/{PAPER_DOI}"
PAPER_SHORT = "Girn et al., Nat. Med. 32, 1543-1554 (2026)"
PAPER_CITATION = (
    "Girn, M., Doss, M. K., Roseman, L. et al. An international mega-analysis "
    "of psychedelic drug effects on brain circuit function. "
    "Nat. Med. 32, 1543-1554 (2026). https://doi.org/10.1038/s41591-026-04287-9"
)

#: Drug classes examined in the paper, in first-mention order.
DRUG_CLASSES = ("Psilocybin", "LSD", "DMT", "Mescaline", "Ayahuasca")


@dataclass(frozen=True)
class Dataset:
    """One resting-state fMRI dataset included in the mega-analysis."""

    publication: str
    year: int
    reference: int
    drugs: tuple[str, ...]
    dosage: str
    timing: str
    design: str
    n_drug: int
    n_placebo: int
    n_unique: int
    country: str
    institution: str

    @property
    def label(self) -> str:
        return f"{self.publication} {self.year}"

    @property
    def drug_label(self) -> str:
        return ", ".join(self.drugs)


@lru_cache(maxsize=1)
def load_datasets() -> tuple[Dataset, ...]:
    """Load Table 1 of the paper as structured records."""

    resource = files("psychedelic_sim").joinpath("data/datasets.csv")
    with resource.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return tuple(
        Dataset(
            publication=row["publication"],
            year=int(row["year"]),
            reference=int(row["reference"]),
            drugs=tuple(part.strip() for part in row["drugs"].split(";")),
            dosage=row["dosage"],
            timing=row["timing"],
            design=row["design"],
            n_drug=int(row["n_drug"]),
            n_placebo=int(row["n_placebo"]),
            n_unique=int(row["n_unique"]),
            country=row["country"],
            institution=row["institution"],
        )
        for row in rows
    )


@lru_cache(maxsize=1)
def load_findings() -> dict:
    """Load the structured qualitative findings extracted from the paper."""

    resource = files("psychedelic_sim").joinpath("data/findings.json")
    with resource.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def load_eeg_sources() -> tuple[dict, ...]:
    """Load the EEG/wave dataset source records."""

    resource = files("psychedelic_sim").joinpath("data/EEG_SOURCES.json")
    with resource.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return tuple(data["datasets"])


def total_unique_participants() -> int:
    return sum(dataset.n_unique for dataset in load_datasets())


def drug_names() -> tuple[str, ...]:
    """Return the drug classes examined in the paper."""

    return DRUG_CLASSES


def format_literature() -> str:
    """Render a compact summary of the paper's data for the CLI."""

    datasets = load_datasets()
    findings = load_findings()
    samples = findings["samples"]
    signature = findings["core_signature"]

    lines = [
        "Empirical grounding: psychedelic rsfMRI mega-analysis",
        "=" * 62,
        f"Paper    : {PAPER_TITLE}",
        f"Citation : {PAPER_SHORT}",
        f"DOI      : {PAPER_DOI}",
        "",
        (
            f"Design   : {samples['datasets']} datasets, "
            f"{len(samples['drugs'])} drugs, "
            f"{samples['continents']} continents, "
            f"{samples['countries']} countries"
        ),
        (
            f"Sample   : {samples['table1_unique_participants']} unique "
            f"participants, {samples['table1_connectomes']} connectomes (Table 1)"
        ),
        "",
        "Included datasets:",
        "  #  Study                          Drug(s)                       n   Country",
    ]
    for index, dataset in enumerate(datasets, start=1):
        drugs = dataset.drug_label
        lines.append(
            f"  {index:2d}  {dataset.label:<30} {drugs:<28} "
            f"{dataset.n_unique:3d}   {dataset.country}"
        )

    lines.extend(
        [
            "",
            "Core cross-drug signature:",
            f"  Between network : {signature['between_network']}",
            f"  Within network  : {signature['within_network']}",
            f"  Subcortical     : {signature['subcortical']}",
            "",
            "Robust between-network increases without GSR:",
            "  " + ", ".join(findings["robust_between_network_increases_without_gsr"]),
            "",
            "Qualitative drug ordering (used to orient the drug profiles):",
            "  DMT (largest response) > LSD ~ psilocybin > mescaline;",
            "  ayahuasca is the most idiosyncratic profile.",
            "",
            "EEG/wave recording sources (not bundled):",
        ]
    )
    for source in load_eeg_sources():
        lines.append(f"  {source['name']}: {source['url']}")
    lines.append("")
    lines.append("References: docs/references.md (67 entries)")
    lines.append(
        "Caveat: mapping group-level fMRI effects onto the ten abstract "
        "control axes is an interpretive analogy, not a fitted model."
    )
    return "\n".join(lines)
