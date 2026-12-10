"""Cross-check of the paper's drug profiles against the simulator.

The data in this module are extracted from the rsfMRI mega-analysis
(see :mod:`psychedelic_sim.literature`). No raw EEG/wave recordings are
bundled; the available data are the extracted dataset table and
structured findings. The simulator itself remains an abstract toy
model: this module uses the paper's reported drug ordering and
network-level claims as qualitative expectations, maps each paper
drug to the simulator profile that encodes its reported profile, and
runs each profile's own control vector through the information-flow
analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

from .dynamics import CognitiveDynamics
from .information import InformationConfig, InformationPoint, analyze_information_point
from .literature import PAPER_DOI, PAPER_TITLE, load_findings
from .profiles import DRUG_PROFILES

#: Paper drug name -> simulator profile name.
PAPER_TO_PROFILE = {
    "psilocybin": "psilocybin",
    "lsd": "lsd",
    "dmt": "dmt",
    "mescaline": "mescaline",
    "ayahuasca": "ayahuasca",
}

#: Paper response ordering (most to least strong). Ayahuasca is the
#: idiosyncratic profile.
PAPER_ORDER = ("dmt", "lsd", "psilocybin", "mescaline", "ayahuasca")

#: Drugs whose paper claim is increased between-network coupling (C up).
#: Ayahuasca is the documented exception (reduced between-network coupling).
C_UP_DRUGS = ("psilocybin", "lsd", "dmt", "mescaline")

#: Baseline coupling, used to test the direction of C.
BASELINE_C = 0.5

#: Width of the per-drug summary in the formatted output.
_SUMMARY_WIDTH = 72


@dataclass(frozen=True)
class BrainDrugResult:
    """One paper drug: metadata, its simulator profile, and information metrics."""

    paper_drug: str
    profile_name: str
    datasets: int
    connectomes: int
    summary: str
    axes: dict[str, float]
    info: InformationPoint
    c_direction: str
    c_direction_matches: bool


@dataclass(frozen=True)
class BrainResult:
    """The cross-check outcome over all paper drugs."""

    paper_title: str
    paper_doi: str
    signature: dict
    drugs: tuple[BrainDrugResult, ...]
    c_order_ok: bool


def _config_for(profile) -> InformationConfig:
    """Build an information config whose base parameters are ``profile``."""

    return InformationConfig(
        base_params=tuple(float(value) for value in profile.as_array()),
        low=0.0,
        high=1.0,
        grid=3,
        seed=42,
        n_starts=4,
        settle_steps=4000,
        sample_steps=1200,
        sample_every=5,
        initial_scale=0.6,
        bins=8,
        local_max_distance=1,
        e_level=None,
    )


def run_brain() -> BrainResult:
    """Cross-check the paper's drug profiles against the simulator."""

    findings = load_findings()
    signature = findings["core_signature"]
    drugs: list[BrainDrugResult] = []

    for paper_drug in PAPER_ORDER:
        profile = DRUG_PROFILES[PAPER_TO_PROFILE[paper_drug]]
        info = findings["drug_specific"][paper_drug]
        config = _config_for(profile)
        point = analyze_information_point(
            float(profile.C), config=config, dynamics=CognitiveDynamics()
        )
        actual_up = float(profile.C) > BASELINE_C
        expected_up = paper_drug in C_UP_DRUGS
        drugs.append(
            BrainDrugResult(
                paper_drug=paper_drug,
                profile_name=PAPER_TO_PROFILE[paper_drug],
                datasets=int(info["datasets"]),
                connectomes=int(info["connectomes"]),
                summary=info["summary"],
                axes=profile.as_dict(),
                info=point,
                c_direction="up" if actual_up else "down",
                c_direction_matches=(actual_up == expected_up),
            )
        )

    c_order_ok = all(
        drugs[index].info.c >= drugs[index + 1].info.c
        for index in range(len(drugs) - 1)
    )

    return BrainResult(
        paper_title=PAPER_TITLE,
        paper_doi=PAPER_DOI,
        signature=signature,
        drugs=tuple(drugs),
        c_order_ok=c_order_ok,
    )


def _short(text: str, width: int = _SUMMARY_WIDTH) -> str:
    if len(text) <= width:
        return text
    return text[:width].rstrip() + " ..."


def format_brain(result: BrainResult) -> str:
    """Render the cross-check summary."""

    lines = [
        "Brain-data cross-check: psychedelic rsfMRI mega-analysis",
        "=" * 70,
        f"Paper    : {result.paper_title}",
        f"DOI      : {result.paper_doi}",
        "",
        "Core cross-drug signature:",
    ]
    for key in ("between_network", "within_network", "subcortical", "hierarchy"):
        lines.append(f"  {key.replace('_', ' ')} : {result.signature[key]}")

    lines.extend(
        [
            "",
            "Direction checks:",
            (
                "  C up (paper: between-network coupling increases; "
                "ayahuasca is the exception) : "
                + ", ".join(
                    f"{drug.c_direction} {'ok' if drug.c_direction_matches else 'MISMATCH'}"
                    for drug in result.drugs
                )
            ),
            (
                "  C ordering (paper: DMT > LSD ~ psilocybin > mescaline; "
                "ayahuasca idiosyncratic) : "
                + ("ok" if result.c_order_ok else "MISMATCH")
            ),
        ]
    )

    lines.extend(
        [
            "",
            "Per-drug information metrics at the profile's own control vector:",
        ]
    )
    for drug in result.drugs:
        info = drug.info
        lines.append(
            f"  {drug.paper_drug} (profile {drug.profile_name}): "
            f"DS={drug.datasets}, CN={drug.connectomes}, "
            f"C={info.c:.2f}, meanMI={info.mean_mi:.4f}, "
            f"localMI={info.local_mi:.4f}, globalMI={info.global_mi:.4f}, "
            f"TE={info.mean_transfer_entropy:.4f}, "
            f"Hrate={info.mean_entropy_rate:.4f}, "
            f"dynamic={'yes' if info.dynamic else 'no'}"
        )

    lines.extend(
        [
            "",
            "Axes behind each profile (P E R C A S G M T N):",
        ]
    )
    axis_names = ("P", "E", "R", "C", "A", "S", "G", "M", "T", "N")
    header = f"{'profile':<12}" + " ".join(f"{name:>5}" for name in axis_names)
    lines.append(header)
    lines.append("-" * len(header))
    for drug in result.drugs:
        values = " ".join(f"{drug.axes[name]:5.2f}" for name in axis_names)
        lines.append(f"{drug.profile_name:<12} {values}")

    lines.extend(
        [
            "",
            "Per-drug reported summary (from the paper):",
        ]
    )
    for drug in result.drugs:
        lines.append(f"  {drug.paper_drug:<10} {_short(drug.summary)}")

    lines.extend(
        [
            "",
            "Caveat: the mapping from group-level fMRI effects to the ten",
            "abstract control axes is an interpretive analogy, not a fitted model.",
        ]
    )
    return "\n".join(lines)
