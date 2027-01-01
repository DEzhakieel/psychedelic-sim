"""Fit the ten-axis control vector to EEG effect sizes.

The fit is deliberately modest about what EEG can identify. Empirical drug
effects are reduced to scale-free features (see
:mod:`psychedelic_sim.eeg_features`), standardised by the between-subject
variability of the placebo condition. The simulator is reduced to the same
features, standardised by a deterministic design over the mapped control axes
(not by the tiny stochastic spread of a single placebo state). A regularised,
derivative-free search maximises the weighted correlation between the simulated
and empirical effect patterns. A non-negative gain then absorbs the arbitrary
scale of the two modalities, and the reported R2 is the squared correlation of
the scaled patterns.

Only the axes that have a documented feature mapping are free; the remaining
axes stay at their literature prior and are reported as fixed. The result is a
*correspondence fit* between two different kinds of measurement, not a
biophysical inversion.
"""

from __future__ import annotations

import csv
import json
import math
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from .dynamics import CognitiveDynamics
from .eeg_features import (
    AXIS_FEATURES,
    FEATURE_NAMES,
    FEATURE_WEIGHTS,
    FeatureSet,
    baseline_parameters,
    simulator_features,
)
from .params import PARAMETER_NAMES, ParameterTarget
from .profiles import DRUG_PROFILES

#: Conditions expected in the feature table.
PLACEBO = "placebo"
DRUG = "drug"

#: Required columns in the feature table.
REQUIRED_COLUMNS = ("dataset", "drug", "subject", "condition")


@dataclass(frozen=True)
class EmpiricalEffect:
    """Standardised drug-vs-placebo effect for one drug."""

    drug: str
    features: dict[str, float]
    n_subjects: int
    datasets: tuple[str, ...]
    diagnostics: dict[str, dict[str, float]]


@dataclass(frozen=True)
class FitConfig:
    """Settings for the regularised fit."""

    seed: int = 42
    dt: float = 0.01
    settle_steps: int = 3000
    sample_steps: int = 2000
    n_baseline: int = 6
    n_candidate: int = 1
    baseline_noise: float = 0.15
    n_design: int = 12
    design_low: float = 0.15
    design_high: float = 0.85
    regularization: float = 0.02
    maxiter: int = 40
    maxfev: int = 120
    min_subjects: int = 3

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.settle_steps < 0:
            raise ValueError("settle_steps must be non-negative")
        if self.sample_steps < 200:
            raise ValueError("sample_steps must be at least 200")
        if self.n_baseline < 2:
            raise ValueError("n_baseline must be at least 2")
        if self.n_candidate < 1:
            raise ValueError("n_candidate must be at least 1")
        if not 0.0 <= self.baseline_noise <= 1.0:
            raise ValueError("baseline_noise must lie in [0, 1]")
        if self.n_design < 2:
            raise ValueError("n_design must be at least 2")
        if not 0.0 <= self.design_low < self.design_high <= 1.0:
            raise ValueError("design bounds must satisfy 0 <= low < high <= 1")
        if self.regularization < 0.0:
            raise ValueError("regularization must be non-negative")
        if self.maxiter < 1:
            raise ValueError("maxiter must be positive")
        if self.maxfev < 1:
            raise ValueError("maxfev must be positive")
        if self.min_subjects < 1:
            raise ValueError("min_subjects must be positive")


@dataclass(frozen=True)
class FitDrugResult:
    """Fit outcome for one drug."""

    drug: str
    prior: dict[str, float]
    fitted: dict[str, float]
    identified_axes: tuple[str, ...]
    fixed_axes: tuple[str, ...]
    empirical_z: dict[str, float]
    simulated_z: dict[str, float]
    gain: float
    correlation: float
    r2: float
    objective: float
    n_subjects: int
    datasets: tuple[str, ...]
    identifiability: dict[str, float]
    diagnostics: dict[str, dict[str, float]]

    def to_dict(self) -> dict:
        return {
            "drug": self.drug,
            "prior": {name: float(value) for name, value in self.prior.items()},
            "fitted": {name: float(value) for name, value in self.fitted.items()},
            "identified_axes": list(self.identified_axes),
            "fixed_axes": list(self.fixed_axes),
            "empirical_z": {name: float(value) for name, value in self.empirical_z.items()},
            "simulated_z": {name: float(value) for name, value in self.simulated_z.items()},
            "gain": float(self.gain),
            "correlation": float(self.correlation),
            "r2": float(self.r2),
            "objective": float(self.objective),
            "n_subjects": int(self.n_subjects),
            "datasets": list(self.datasets),
            "identifiability": {
                name: float(value) for name, value in self.identifiability.items()
            },
            "diagnostics": {
                name: {key: float(value) for key, value in values.items()}
                for name, values in self.diagnostics.items()
            },
        }


@dataclass(frozen=True)
class FitResult:
    """The fit outcome over all drugs in the feature table."""

    config: FitConfig
    drugs: tuple[FitDrugResult, ...]
    input_path: str

    def to_dict(self) -> dict:
        return {
            "input": self.input_path,
            "config": {
                "seed": int(self.config.seed),
                "dt": float(self.config.dt),
                "settle_steps": int(self.config.settle_steps),
                "sample_steps": int(self.config.sample_steps),
                "n_baseline": int(self.config.n_baseline),
                "n_candidate": int(self.config.n_candidate),
                "baseline_noise": float(self.config.baseline_noise),
                "n_design": int(self.config.n_design),
                "design_low": float(self.config.design_low),
                "design_high": float(self.config.design_high),
                "regularization": float(self.config.regularization),
                "maxiter": int(self.config.maxiter),
                "maxfev": int(self.config.maxfev),
                "min_subjects": int(self.config.min_subjects),
            },
            "drugs": [drug.to_dict() for drug in self.drugs],
        }


# ---------------------------------------------------------------------------
# Feature table loading and empirical effects
# ---------------------------------------------------------------------------


def _as_float(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "na", "none", "null"}:
        return None
    try:
        result = float(text)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def load_feature_rows(path: str | Path) -> list[dict]:
    """Load a feature CSV produced by ``scripts/fetch_features.py``."""

    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("feature table has no header")
        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise ValueError(
                "feature table is missing required columns: " + ", ".join(missing)
            )
        rows: list[dict] = []
        for raw in reader:
            row = dict(raw)
            row["dataset"] = str(row.get("dataset", "")).strip()
            row["drug"] = str(row.get("drug", "")).strip().lower()
            row["subject"] = str(row.get("subject", "")).strip()
            row["condition"] = str(row.get("condition", "")).strip().lower()
            for feature in FEATURE_NAMES:
                row[feature] = _as_float(row.get(feature))
            rows.append(row)
    return rows


def _mean_features(rows: Sequence[Mapping]) -> dict[str, float]:
    averages: dict[str, float] = {}
    for feature in FEATURE_NAMES:
        values = []
        for row in rows:
            value = _as_float(row.get(feature))
            if value is not None:
                values.append(value)
        if values:
            averages[feature] = float(np.mean(values))
    return averages


def empirical_effects_from_rows(
    rows: Iterable[Mapping],
    *,
    min_subjects: int = 3,
) -> dict[str, EmpiricalEffect]:
    """Reduce a feature table to standardised drug-vs-placebo effects."""

    grouped: dict[str, dict[tuple[str, str], dict[str, list[Mapping]]]] = {}
    datasets: dict[str, set[str]] = {}
    for row in rows:
        drug = str(row.get("drug", "")).strip().lower()
        condition = str(row.get("condition", "")).strip().lower()
        if not drug or condition not in {PLACEBO, DRUG}:
            continue
        dataset = str(row.get("dataset", "")).strip()
        subject = str(row.get("subject", "")).strip()
        key = (dataset, subject)
        bucket = grouped.setdefault(drug, {}).setdefault(
            key, {PLACEBO: [], DRUG: []}
        )
        bucket[condition].append(row)
        datasets.setdefault(drug, set()).add(dataset)

    effects: dict[str, EmpiricalEffect] = {}
    for drug, subjects in grouped.items():
        deltas: dict[str, list[float]] = {feature: [] for feature in FEATURE_NAMES}
        placebo_values: dict[str, list[float]] = {
            feature: [] for feature in FEATURE_NAMES
        }
        included = 0
        for (_, _), bucket in sorted(subjects.items()):
            if not bucket[PLACEBO] or not bucket[DRUG]:
                continue
            placebo = _mean_features(bucket[PLACEBO])
            active = _mean_features(bucket[DRUG])
            if not placebo or not active:
                continue
            included += 1
            for feature in FEATURE_NAMES:
                if feature in placebo and feature in active:
                    placebo_values[feature].append(float(placebo[feature]))
                    deltas[feature].append(float(active[feature]) - float(placebo[feature]))
        if included < min_subjects:
            continue

        features: dict[str, float] = {}
        diagnostics: dict[str, dict[str, float]] = {}
        for feature in FEATURE_NAMES:
            values = deltas[feature]
            baseline = placebo_values[feature]
            if len(values) < min_subjects or not baseline:
                continue
            mean_delta = float(np.mean(values))
            mean_placebo = float(np.mean(baseline))
            sd_placebo = float(np.std(baseline, ddof=1)) if len(baseline) > 1 else 0.0
            scale = max(sd_placebo, 1e-3, 0.02 * abs(mean_placebo))
            features[feature] = mean_delta / scale
            diagnostics[feature] = {
                "mean_delta": mean_delta,
                "mean_placebo": mean_placebo,
                "sd_placebo": sd_placebo,
                "scale": scale,
                "n": float(len(values)),
            }
        if not features:
            continue
        effects[drug] = EmpiricalEffect(
            drug=drug,
            features=features,
            n_subjects=included,
            datasets=tuple(sorted(datasets.get(drug, set()))),
            diagnostics=diagnostics,
        )
    return effects


# ---------------------------------------------------------------------------
# Simulator side of the fit
# ---------------------------------------------------------------------------


def _feature_matrix(
    theta: Sequence[float],
    *,
    config: FitConfig,
    seeds: Sequence[int],
    dynamics: CognitiveDynamics,
) -> np.ndarray:
    vectors = []
    for seed in seeds:
        features = simulator_features(
            theta,
            dynamics=dynamics,
            seed=int(seed),
            dt=config.dt,
            settle_steps=config.settle_steps,
            sample_steps=config.sample_steps,
        )
        vectors.append(features.as_array())
    return np.asarray(vectors, dtype=float)


def _baseline_centre_scale(
    config: FitConfig, dynamics: CognitiveDynamics
) -> tuple[np.ndarray, np.ndarray]:
    """Placebo centre and the model's response scale for each feature.

    The scale is the spread of features over a fixed design of control
    vectors, not the tiny stochastic spread of the placebo state. This makes
    simulated effect sizes comparable to the between-subject EEG effect
    sizes: both measure how far a condition moves the observable relative to
    the variability of the reference condition.
    """

    theta = baseline_parameters(config.baseline_noise)
    seeds = [config.seed + 1000 + index for index in range(config.n_baseline)]
    matrix = _feature_matrix(
        theta, config=config, seeds=seeds, dynamics=dynamics
    )
    with np.errstate(invalid="ignore"):
        centre = np.nanmean(matrix, axis=0)

    # A deterministic design over the axes that have an EEG mapping.
    rng = np.random.default_rng(config.seed + 777)
    free = [
        PARAMETER_NAMES.index(axis)
        for axis in AXIS_FEATURES
        if axis in PARAMETER_NAMES
    ]
    design_rows = []
    for index in range(config.n_design):
        draw = theta.copy()
        for axis_index in free:
            draw[axis_index] = rng.uniform(config.design_low, config.design_high)
        features = simulator_features(
            draw,
            dynamics=dynamics,
            seed=config.seed + 3000 + index,
            dt=config.dt,
            settle_steps=config.settle_steps,
            sample_steps=config.sample_steps,
        )
        design_rows.append(features.as_array())
    with np.errstate(invalid="ignore"):
        design = np.asarray(design_rows, dtype=float)
        scale = np.nanstd(design, axis=0)

    scale = np.maximum(scale, 1e-3)
    scale = np.maximum(scale, 0.02 * np.abs(centre))
    return centre, scale


def _candidate_z(
    theta: Sequence[float],
    *,
    config: FitConfig,
    centre: np.ndarray,
    scale: np.ndarray,
    dynamics: CognitiveDynamics,
) -> np.ndarray:
    seeds = [config.seed + 200 + index for index in range(config.n_candidate)]
    matrix = _feature_matrix(
        theta, config=config, seeds=seeds, dynamics=dynamics
    )
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(matrix, axis=0)
    return (mean - centre) / np.maximum(scale, 1e-12)


def _fit_feature_names(effect: EmpiricalEffect) -> tuple[str, ...]:
    return tuple(
        feature
        for feature in FEATURE_NAMES
        if FEATURE_WEIGHTS.get(feature, 0.0) > 0.0
        and effect.features.get(feature) is not None
    )


def _identified_axes(feature_names: Sequence[str]) -> tuple[str, ...]:
    available = set(feature_names)
    axes = [
        axis
        for axis, terms in AXIS_FEATURES.items()
        if any(feature in available for feature, _, _ in terms)
    ]
    return tuple(axis for axis in PARAMETER_NAMES if axis in axes)


def _objective(
    values: np.ndarray,
    *,
    indices: Sequence[int],
    prior: np.ndarray,
    config: FitConfig,
    centre: np.ndarray,
    scale: np.ndarray,
    dynamics: CognitiveDynamics,
    empirical: np.ndarray,
    active: Sequence[int],
    weights: np.ndarray,
) -> float:
    theta = prior.copy()
    theta[list(indices)] = np.clip(values, 0.0, 1.0)
    z = _candidate_z(
        theta,
        config=config,
        centre=centre,
        scale=scale,
        dynamics=dynamics,
    )
    simulated = z[list(active)]
    # The two modalities have an arbitrary relative scale, so only the shape
    # of the effect pattern is identified. Maximising the *signed* weighted
    # correlation gives the search a gradient even when the initial pattern is
    # anti-correlated, where the gain-aware squared error would be flat. The
    # scale factor keeps the loss on the same order as the squared effect
    # sizes; the final gain and R2 are computed from the fitted vector.
    simulated_ss = float(np.sum(weights * simulated**2))
    empirical_ss = float(np.sum(weights * empirical**2))
    if simulated_ss > 0.0 and empirical_ss > 0.0:
        correlation = float(
            np.sum(weights * simulated * empirical)
            / math.sqrt(simulated_ss * empirical_ss)
        )
    else:
        correlation = 0.0
    data_term = empirical_ss * (1.0 - correlation)
    prior_term = float(
        config.regularization * np.sum((np.asarray(values) - prior[list(indices)]) ** 2)
    )
    return data_term + prior_term


def fit_effect(
    effect: EmpiricalEffect,
    *,
    prior: ParameterTarget | None = None,
    config: FitConfig | None = None,
    baseline: tuple[np.ndarray, np.ndarray] | None = None,
) -> FitDrugResult:
    """Fit one drug's control vector to its standardised feature effects."""

    settings = config or FitConfig()
    prior_target = prior or DRUG_PROFILES.get(effect.drug, ParameterTarget())
    prior_vector = prior_target.as_array()
    dynamics = CognitiveDynamics()

    if baseline is None:
        centre, scale = _baseline_centre_scale(settings, dynamics)
    else:
        centre, scale = baseline
    feature_names = _fit_feature_names(effect)
    axes = _identified_axes(feature_names)
    indices = [PARAMETER_NAMES.index(axis) for axis in axes]

    active = [FEATURE_NAMES.index(name) for name in feature_names]
    empirical = np.array([effect.features[name] for name in feature_names], dtype=float)
    weights = np.array([FEATURE_WEIGHTS[name] for name in feature_names], dtype=float)

    # Deterministic simulations at fixed seeds make repeated evaluations
    # identical, so cache them. The optimiser revisits nearby points often.
    cache: dict[tuple[float, ...], float] = {}

    def evaluate(values: np.ndarray) -> float:
        clipped = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
        key = tuple(np.round(clipped, 6))
        if key not in cache:
            cache[key] = _objective(
                np.asarray(key),
                indices=indices,
                prior=prior_vector,
                config=settings,
                centre=centre,
                scale=scale,
                dynamics=dynamics,
                empirical=empirical,
                active=active,
                weights=weights,
            )
        return cache[key]

    starts = [prior_vector[list(indices)].copy()]
    for offset in (0.12, -0.12):
        starts.append(np.clip(starts[0] + offset, 0.0, 1.0))
    bounds = [(0.0, 1.0)] * len(indices)

    best = None
    for start in starts:
        result = minimize(
            evaluate,
            x0=start,
            method="Powell",
            bounds=bounds,
            options={
                "maxiter": settings.maxiter,
                "maxfev": settings.maxfev,
                "xtol": 1e-3,
                "ftol": 1e-4,
            },
        )
        value = float(result.fun)
        if best is None or value < best[0]:
            best = (value, np.asarray(result.x, dtype=float))
    assert best is not None
    objective, fitted_values = best

    fitted_vector = prior_vector.copy()
    fitted_vector[list(indices)] = np.clip(fitted_values, 0.0, 1.0)

    simulated_z = _candidate_z(
        fitted_vector,
        config=settings,
        centre=centre,
        scale=scale,
        dynamics=dynamics,
    )
    active_simulated = simulated_z[active]
    denominator = float(np.sum(weights * active_simulated**2))
    numerator = float(np.sum(weights * active_simulated * empirical))
    gain = max(0.0, numerator / denominator) if denominator > 0.0 else 0.0
    ss_tot = float(np.sum(weights * empirical**2))
    correlation = (
        float(numerator / math.sqrt(denominator * ss_tot))
        if denominator > 0.0 and ss_tot > 0.0
        else 0.0
    )
    residual = gain * active_simulated - empirical
    ss_res = float(np.sum(weights * residual**2))
    r2 = 0.0 if ss_tot <= 0.0 else float(1.0 - ss_res / ss_tot)

    identifiability: dict[str, float] = {}
    for position, (_, axis) in enumerate(zip(indices, axes)):
        changes = []
        for direction in (0.1, -0.1):
            trial = fitted_values.copy()
            trial[position] = float(np.clip(trial[position] + direction, 0.0, 1.0))
            trial_value = evaluate(trial)
            changes.append(trial_value - objective)
        identifiability[axis] = float(max(changes))

    empirical_map = {
        name: float(effect.features[name]) for name in feature_names
    }
    simulated_map = {
        name: float(simulated_z[FEATURE_NAMES.index(name)]) for name in feature_names
    }
    fitted_map = {
        name: float(fitted_vector[PARAMETER_NAMES.index(name)])
        for name in PARAMETER_NAMES
    }
    prior_map = {
        name: float(prior_vector[PARAMETER_NAMES.index(name)])
        for name in PARAMETER_NAMES
    }
    fixed = tuple(axis for axis in PARAMETER_NAMES if axis not in axes)

    return FitDrugResult(
        drug=effect.drug,
        prior=prior_map,
        fitted=fitted_map,
        identified_axes=axes,
        fixed_axes=fixed,
        empirical_z=empirical_map,
        simulated_z=simulated_map,
        gain=gain,
        correlation=correlation,
        r2=r2,
        objective=objective,
        n_subjects=effect.n_subjects,
        datasets=effect.datasets,
        identifiability=identifiability,
        diagnostics=effect.diagnostics,
    )


def fit_profiles(
    effects: Mapping[str, EmpiricalEffect] | Iterable[EmpiricalEffect],
    *,
    priors: Mapping[str, ParameterTarget] | None = None,
    config: FitConfig | None = None,
    input_path: str = "",
) -> FitResult:
    """Fit every available drug and collect the results."""

    if isinstance(effects, Mapping):
        items = list(effects.values())
    else:
        items = list(effects)
    settings = config or FitConfig()
    prior_map = dict(priors or DRUG_PROFILES)
    # The standardisation baseline is identical across drugs; simulate it once.
    baseline = (
        _baseline_centre_scale(settings, CognitiveDynamics()) if items else None
    )
    results = []
    for effect in sorted(items, key=lambda item: item.drug):
        prior = prior_map.get(effect.drug)
        results.append(
            fit_effect(effect, prior=prior, config=settings, baseline=baseline)
        )
    return FitResult(
        config=settings,
        drugs=tuple(results),
        input_path=str(input_path),
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def format_fit(result: FitResult) -> str:
    lines = [
        "Fitted EEG model",
        "=" * 78,
        f"Input          : {result.input_path or '-'}",
        f"Seed           : {result.config.seed}",
        f"Regularization : {result.config.regularization:g}",
        f"Baseline noise : N={result.config.baseline_noise:g}",
        "",
        "Fit quality:",
        f"  {'drug':<12}{'n':>5}{'features':>10}{'gain':>7}{'corr':>7}"
        f"{'R2':>8}{'objective':>12}  datasets",
    ]
    for drug in result.drugs:
        lines.append(
            f"  {drug.drug:<12}{drug.n_subjects:>5}{len(drug.empirical_z):>10}"
            f"{drug.gain:>7.2f}{drug.correlation:>7.2f}{drug.r2:>8.3f}"
            f"{drug.objective:>12.4f}  {', '.join(drug.datasets)}"
        )

    lines.extend(
        [
            "",
            "Fitted control vectors (P E R C A S G M T N):",
            f"  {'drug':<12}" + "".join(f"{name:>6}" for name in PARAMETER_NAMES),
        ]
    )
    for drug in result.drugs:
        values = "".join(f"{drug.fitted[name]:6.2f}" for name in PARAMETER_NAMES)
        lines.append(f"  {drug.drug:<12}{values}")

    lines.extend(
        [
            "",
            "Axes constrained by EEG vs held at the literature prior:",
        ]
    )
    for drug in result.drugs:
        lines.append(
            f"  {drug.drug:<12} fitted: {', '.join(drug.identified_axes) or '-'};"
            f" fixed: {', '.join(drug.fixed_axes) or '-'}"
        )

    lines.extend(
        [
            "",
            "Effect sizes (z; empirical -> simulated):",
        ]
    )
    for drug in result.drugs:
        pairs = ", ".join(
            f"{name} {drug.empirical_z[name]:+.2f}->"
            f"{drug.gain * drug.simulated_z[name]:+.2f}"
            for name in drug.empirical_z
        )
        lines.append(f"  {drug.drug:<12} {pairs}")

    weak = {
        drug.drug: [axis for axis, value in drug.identifiability.items() if value < 0.01]
        for drug in result.drugs
    }
    weak = {drug: axes for drug, axes in weak.items() if axes}
    if weak:
        lines.extend(["", "Weakly identified axes (objective change < 0.01 for +/-0.1):"])
        for drug, axes in weak.items():
            lines.append(f"  {drug:<12} {', '.join(axes)}")

    lines.extend(
        [
            "",
            "Caveat: this is a correspondence fit between scale-free EEG features and",
            "an abstract eight-process, ten-axis system. Absolute frequencies and",
            "amplitudes are not identified; the fitted axes are those with a",
            "documented feature mapping.",
        ]
    )
    return "\n".join(lines)


def write_fit_json(result: FitResult, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return destination


def _feature_display_name(name: str) -> str:
    return textwrap.fill(name.replace("_", " "), width=14)


def plot_fit(result: FitResult, path: str | Path) -> Path:
    """Draw the empirical effect pattern and the fitted control vector."""

    drugs = list(result.drugs)
    if not drugs:
        raise ValueError("no fit results to plot")

    figure, axes_grid = plt.subplots(
        len(drugs),
        2,
        figsize=(13.2, 4.6 * len(drugs)),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.35, 1.0]},
        squeeze=False,
    )

    empirical_color = "#3b6ea5"
    simulated_color = "#d9793b"
    fitted_color = "#b8323c"
    prior_color = "#666666"
    fixed_color = "#8f8f8f"

    for row, drug in enumerate(drugs):
        effect_axis, control_axis = axes_grid[row]

        names = list(drug.empirical_z)
        labels = [_feature_display_name(name) for name in names]
        empirical = np.asarray(
            [drug.empirical_z[name] for name in names], dtype=float
        )
        simulated = np.asarray(
            [drug.gain * drug.simulated_z[name] for name in names], dtype=float
        )
        positions = np.arange(len(names))
        width = 0.36
        empirical_bars = effect_axis.bar(
            positions - width / 2.0,
            empirical,
            width,
            label="EEG effect (empirical)",
            color=empirical_color,
            edgecolor="white",
            linewidth=0.6,
        )
        simulated_bars = effect_axis.bar(
            positions + width / 2.0,
            simulated,
            width,
            label=f"simulator effect (gain {drug.gain:.2f})",
            color=simulated_color,
            edgecolor="white",
            linewidth=0.6,
        )
        for bars, values, color in (
            (empirical_bars, empirical, empirical_color),
            (simulated_bars, simulated, simulated_color),
        ):
            for bar, value in zip(bars, values):
                effect_axis.annotate(
                    f"{value:+.2f}",
                    (bar.get_x() + bar.get_width() / 2.0, value),
                    xytext=(0.0, 3.5 if value >= 0.0 else -3.5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if value >= 0.0 else "top",
                    fontsize=7,
                    color=color,
                )
        effect_axis.axhline(0.0, color="#333333", linewidth=0.8)
        low = min(0.0, float(empirical.min()), float(simulated.min()))
        high = max(0.0, float(empirical.max()), float(simulated.max()))
        span = max(high - low, 1e-6)
        effect_axis.set_ylim(low - 0.20 * span, high + 0.22 * span)
        effect_axis.set_xticks(positions)
        effect_axis.set_xticklabels(labels, fontsize=8.5)
        effect_axis.set_ylabel("standardised effect (z)")
        effect_axis.grid(axis="y", alpha=0.22, linewidth=0.6)
        effect_axis.set_axisbelow(True)
        effect_axis.legend(
            loc="best",
            fontsize=8,
            frameon=True,
            framealpha=0.92,
            edgecolor="#d0d0d0",
        )
        effect_axis.set_title(
            f"{drug.drug} (n={drug.n_subjects})   "
            f"\u03c1 = {drug.correlation:.2f}   R\u00b2 = {drug.r2:.3f}   "
            f"gain = {drug.gain:.2f}",
            loc="left",
            fontsize=10.5,
            fontweight="bold",
        )

        axis_names = list(PARAMETER_NAMES)
        x_positions = np.arange(len(axis_names))
        prior_values = np.asarray(
            [drug.prior[name] for name in axis_names], dtype=float
        )
        fitted_values = np.asarray(
            [drug.fitted[name] for name in axis_names], dtype=float
        )
        identified = set(drug.identified_axes)
        for position, name, prior_value, fitted_value in zip(
            x_positions, axis_names, prior_values, fitted_values
        ):
            if name in identified:
                control_axis.vlines(
                    position,
                    prior_value,
                    fitted_value,
                    color=fitted_color,
                    alpha=0.5,
                    linewidth=2.0,
                    zorder=1,
                )
        control_axis.plot(
            x_positions,
            prior_values,
            linestyle="none",
            marker="o",
            markersize=7.5,
            markerfacecolor="white",
            markeredgecolor=prior_color,
            markeredgewidth=1.4,
            label="prior",
            zorder=3,
        )
        identified_mask = [name in identified for name in axis_names]
        identified_positions = x_positions[identified_mask]
        identified_values = fitted_values[identified_mask]
        control_axis.scatter(
            identified_positions,
            identified_values,
            s=52,
            color=fitted_color,
            edgecolors="white",
            linewidths=0.8,
            label="fitted (EEG-constrained)",
            zorder=4,
        )
        fixed_mask = ~np.asarray(identified_mask, dtype=bool)
        if fixed_mask.any():
            control_axis.scatter(
                x_positions[fixed_mask],
                fitted_values[fixed_mask],
                s=46,
                color=fixed_color,
                marker="x",
                linewidths=1.5,
                label="fixed at prior",
                zorder=4,
            )
        for position, name, value in zip(x_positions, axis_names, fitted_values):
            if name in identified:
                control_axis.annotate(
                    f"{value:.2f}",
                    (position, value),
                    xytext=(0.0, 8.0),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color=fitted_color,
                    fontweight="bold",
                )
        control_axis.set_xticks(x_positions)
        control_axis.set_xticklabels(axis_names, fontsize=9)
        for tick_label, name in zip(
            control_axis.get_xticklabels(), axis_names
        ):
            tick_label.set_color("#222222" if name in identified else "#999999")
            if name in identified:
                tick_label.set_fontweight("bold")
        control_axis.set_ylim(-0.05, 1.16)
        control_axis.set_yticks(np.linspace(0.0, 1.0, 5))
        control_axis.set_ylabel("control value")
        control_axis.grid(axis="y", alpha=0.22, linewidth=0.6)
        control_axis.set_axisbelow(True)
        control_axis.legend(
            loc="best",
            fontsize=7.5,
            frameon=True,
            framealpha=0.92,
            edgecolor="#d0d0d0",
        )
        control_axis.set_title(
            "Control vector: prior \u2192 fitted",
            loc="left",
            fontsize=10.5,
            fontweight="bold",
        )

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)
    return destination
