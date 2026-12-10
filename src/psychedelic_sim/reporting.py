"""Reports and data exports for the dynamical-systems experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .bifurcation import BifurcationResult
from .causal import CausalResult
from .experiment import ExperimentResult
from .koopman import KoopmanResult
from .information import InformationResult
from .literature import PAPER_DOI_URL, PAPER_SHORT
from .params import (
    PARAMETER_NAMES,
    PROCESS_COLUMNS,
    THETA_COLUMNS,
)
from .profiles import PHENOMENOLOGY
from .recovery import RecoveryResult
from .regime_map import RegimeMapResult
from .mechanism import MechanismResult


def format_summary(result: ExperimentResult) -> str:
    summary = result.summary()
    config = summary["config"]
    lines = [
        "Artificial Psychedelic State - Dynamical Systems Experiment",
        "=" * 68,
        f"profile      : {config['profile']}",
    ]
    map_entry = PHENOMENOLOGY.get(config["profile"])
    if map_entry is not None:
        lines.extend(
            [
                f"perturbation : {map_entry['perturbation']}",
                f"expected     : {map_entry['expected']}",
            ]
        )
    lines.extend(
        [
            f"duration     : {config['duration']:.1f} time units",
            f"dt           : {config['dt']:.4f}",
            f"seed         : {config['seed']}",
            f"checkpoints  : {config['checkpoints']}",
            f"multi-starts : {config['n_starts']}",
            "",
            "Phase landscape (fixed-theta analysis):",
            "  alpha      P       E       C      LLE       n   regime",
        ]
    )

    for row in result.phase_rows():
        lines.append(
            f"  {row['alpha']:5.2f}  {row['P']:6.3f}  {row['E']:6.3f}"
            f"  {row['C']:6.3f}  {row['lyapunov']:+8.4f}"
            f"  {row['n_attractors']:3d}   {row['regime']}"
        )

    lines.extend(["", "Detected transitions:"])
    if result.transitions:
        for transition in result.transitions:
            lines.append(
                f"  {transition['from_regime']} -> {transition['to_regime']}"
                f" at alpha~{transition['alpha']:.2f}"
                f" (E~{transition['E']:.3f},"
                f" LLE {transition['lyapunov_before']:+.4f} ->"
                f" {transition['lyapunov_after']:+.4f})"
            )
    else:
        lines.append("  none detected at the current checkpoint resolution")

    settle = summary["settle"]
    settle_theta = dict(zip(PARAMETER_NAMES, settle["theta"]))
    theta_line = "  " + "  ".join(
        f"{name}={settle_theta[name]:.3f}" for name in PARAMETER_NAMES
    )
    lines.extend(
        [
            "",
            "Final settling region:",
            theta_line,
            f"  regime       : {settle['regime']}",
            f"  attractors   : {settle['n_attractors']}",
            f"  LLE          : {settle['lyapunov']:+.4f}",
            f"  control basin: #{settle['control_cluster']}",
            f"  final basin  : #{settle['final_cluster']}",
            (
                "  passed through chaos: "
                f"{'YES' if settle['passed_through_chaos'] else 'no'}"
            ),
            (
                "  new attractor after chaos: "
                f"{'YES' if settle['new_attractor'] else 'no'}"
            ),
            "",
            f"Empirical grounding: {PAPER_SHORT}",
            f"  {PAPER_DOI_URL}",
        ]
    )
    return "\n".join(lines)


def _csv_path(path: str | Path) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".csv":
        destination = destination.with_suffix(".csv")
    return destination


def write_trajectory_csv(result: ExperimentResult, path: str | Path) -> Path:
    destination = _csv_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["t", *THETA_COLUMNS, *PROCESS_COLUMNS]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result.trajectory_rows())
    return destination


def write_phase_csv(result: ExperimentResult, path: str | Path) -> Path:
    destination = _csv_path(path)
    if destination.stem.endswith("_phases"):
        phase_path = destination
    else:
        phase_path = destination.with_name(f"{destination.stem}_phases.csv")
    phase_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "alpha",
        *PARAMETER_NAMES,
        "lyapunov",
        "n_attractors",
        "regime",
    ]
    with phase_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result.phase_rows())
    return phase_path


def write_csv(result: ExperimentResult, path: str | Path) -> tuple[Path, Path]:
    trajectory_path = write_trajectory_csv(result, path)
    phase_path = write_phase_csv(result, path)
    return trajectory_path, phase_path


def write_json(result: ExperimentResult, path: str | Path) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        destination = destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": result.summary(),
        "trajectory": result.trajectory_rows(),
    }
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return destination


def write_summary(result: ExperimentResult, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(format_summary(result) + "\n", encoding="utf-8")
    return destination


def write_regime_map_json(result: RegimeMapResult, path: str | Path) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        destination = destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(result.summary(), handle, indent=2)
        handle.write("\n")
    return destination


def write_recovery_json(result: RecoveryResult, path: str | Path) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        destination = destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(result.summary(), handle, indent=2)
        handle.write("\n")
    return destination


def write_bifurcation_json(result: BifurcationResult, path: str | Path) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        destination = destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(result.summary(), handle, indent=2)
        handle.write("\n")
    return destination


def write_mechanism_json(result: MechanismResult, path: str | Path) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        destination = destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)
        handle.write("\n")
    return destination


def write_causal_json(result: CausalResult, path: str | Path) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        destination = destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)
        handle.write("\n")
    return destination


def write_koopman_json(result: KoopmanResult, path: str | Path) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        destination = destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)
        handle.write("\n")
    return destination


def write_information_json(result: InformationResult, path: str | Path) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        destination = destination.with_suffix(".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)
        handle.write("\n")
    return destination
