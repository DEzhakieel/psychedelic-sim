"""Critical slowing down: recovery time after an explicit perturbation.

Near a bifurcation a dynamical system loses resilience: a small kick to the
state takes longer and longer to relax back. This module makes that statement
operational. At a fixed control vector ``theta`` the system is first settled
onto an attractor, then two trajectories are integrated in parallel:

    x_a(0) = x_ref + delta * u,    ||u|| = 1     (perturbed)
    x_b(0) = x_ref                               (twin / unperturbed)

and the separation is tracked:

    d(t) = || x_a(t) - x_b(t) ||.

Comparing against the unperturbed twin, rather than a fixed point, cancels the
drift of a not-yet-converged reference and isolates the relaxation of the
perturbation itself. The recovery time is the first time the separation falls
back below a fraction of the kick:

    tau( delta, theta ) = min{ t : d(t) <= tolerance * delta }.

Two derived quantities are reported alongside ``tau``:

* the exponential decay rate from a log-linear fit of the separation curve,
  ``d(t) ~ d(0) * exp(-lambda t)``, with e-folding time ``1 / lambda``;
* the amplification ratio ``max_t d(t) / delta``. A ratio well above one means
  the kick grew instead of decaying (unstable / chaotic).

The sweep is deterministic per trial (no noise channel), so any change in
``tau`` along the sweep is a property of the vector field, not of the RNG.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

if not os.environ.get("MPLBACKEND"):
    # Figures are written to disk; never require a GUI/Tk installation.
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np

from .dynamics import STATE_SIZE, CognitiveDynamics
from .params import BASELINE_PARAMETERS, PARAMETER_NAMES

ProgressCallback = Callable[[int, int, "RecoveryPoint"], None]


@dataclass(frozen=True)
class RecoveryTrial:
    """One perturbation-and-return experiment."""

    tau: float | None
    decay_rate: float
    max_ratio: float

    @property
    def recovered(self) -> bool:
        return self.tau is not None

    def to_dict(self) -> dict:
        return {
            "tau": None if self.tau is None else float(self.tau),
            "decay_rate": float(self.decay_rate),
            "max_ratio": float(self.max_ratio),
            "recovered": bool(self.recovered),
        }


@dataclass(frozen=True)
class RecoveryPoint:
    """Recovery statistics at one value of the swept axis."""

    axis: str
    value: float
    theta: np.ndarray
    trials: tuple[RecoveryTrial, ...]

    @property
    def n_trials(self) -> int:
        return len(self.trials)

    @property
    def n_recovered(self) -> int:
        return sum(trial.recovered for trial in self.trials)

    @property
    def recovery_fraction(self) -> float:
        return self.n_recovered / self.n_trials if self.n_trials else 0.0

    @property
    def tau_mean(self) -> float | None:
        values = [trial.tau for trial in self.trials if trial.tau is not None]
        return float(np.mean(values)) if values else None

    @property
    def tau_median(self) -> float | None:
        values = [trial.tau for trial in self.trials if trial.tau is not None]
        return float(np.median(values)) if values else None

    @property
    def decay_rate(self) -> float:
        values = [
            trial.decay_rate
            for trial in self.trials
            if np.isfinite(trial.decay_rate)
        ]
        return float(np.mean(values)) if values else float("nan")

    @property
    def e_folding_time(self) -> float | None:
        rate = self.decay_rate
        return float(1.0 / rate) if np.isfinite(rate) and rate > 0.0 else None

    @property
    def max_ratio(self) -> float:
        return max((trial.max_ratio for trial in self.trials), default=1.0)

    def to_dict(self) -> dict:
        return {
            "axis": self.axis,
            "value": float(self.value),
            "theta": [float(value) for value in self.theta],
            "n_trials": int(self.n_trials),
            "n_recovered": int(self.n_recovered),
            "recovery_fraction": float(self.recovery_fraction),
            "tau_mean": None if self.tau_mean is None else float(self.tau_mean),
            "tau_median": (
                None if self.tau_median is None else float(self.tau_median)
            ),
            "decay_rate": float(self.decay_rate),
            "e_folding_time": (
                None if self.e_folding_time is None else float(self.e_folding_time)
            ),
            "max_ratio": float(self.max_ratio),
            "trials": [trial.to_dict() for trial in self.trials],
        }


def measure_recovery(
    dynamics: CognitiveDynamics,
    theta: np.ndarray,
    *,
    dt: float = 0.01,
    settle_steps: int = 3000,
    perturb: float = 0.1,
    tolerance: float = 0.1,
    max_steps: int = 4000,
    n_trials: int = 4,
    initial_scale: float = 0.05,
    seed: int = 0,
    initial_states: np.ndarray | None = None,
) -> tuple[RecoveryTrial, ...]:
    """Settle, kick by ``perturb``, and measure the return time.

    Each trial settles from its own initial condition (or one row of
    ``initial_states``), records the settled reference state, perturbs one
    copy along a random unit direction, and then integrates the perturbed and
    unperturbed twin trajectories in parallel. The separation between the two
    copies is the perturbation signal; ``tau`` is the first time it falls
    below ``tolerance * perturb``.
    """

    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")
    if perturb <= 0.0:
        raise ValueError("perturb must be positive")
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must be in (0, 1)")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if initial_scale <= 0.0:
        raise ValueError("initial_scale must be positive")

    rng = np.random.default_rng(seed)
    if initial_states is None:
        initials = rng.normal(0.0, initial_scale, size=(n_trials, STATE_SIZE))
    else:
        initials = np.asarray(initial_states, dtype=float)
        if initials.ndim != 2 or initials.shape[1] != STATE_SIZE:
            raise ValueError(
                f"initial_states must have shape (n, {STATE_SIZE}), "
                f"got {initials.shape}"
            )
        n_trials = initials.shape[0]

    trials: list[RecoveryTrial] = []
    for trial in range(n_trials):
        x_ref = dynamics.integrate(
            initials[trial], theta, dt=dt, steps=settle_steps
        )
        if not np.all(np.isfinite(x_ref)):
            trials.append(
                RecoveryTrial(tau=None, decay_rate=float("nan"), max_ratio=float("inf"))
            )
            continue

        direction = rng.normal(size=STATE_SIZE)
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm == 0.0:
            direction = np.ones(STATE_SIZE)
            norm = float(np.linalg.norm(direction))
        direction /= norm

        state = x_ref + perturb * direction
        twin = x_ref.copy()
        times = [0.0]
        distances = [perturb]
        tau: float | None = None
        max_ratio = 1.0

        for step in range(1, max_steps + 1):
            state = dynamics.rk4_step(state, theta, dt, rng=None)
            twin = dynamics.rk4_step(twin, theta, dt, rng=None)
            if not np.all(np.isfinite(state)) or not np.all(np.isfinite(twin)):
                break
            distance = float(np.linalg.norm(state - twin))
            times.append(step * dt)
            distances.append(distance)
            max_ratio = max(max_ratio, distance / perturb)
            if distance <= tolerance * perturb:
                tau = step * dt
                break

        decay_rate = _fit_decay_rate(
            np.asarray(times),
            np.asarray(distances),
            perturb=perturb,
            tolerance=tolerance,
        )
        trials.append(
            RecoveryTrial(tau=tau, decay_rate=decay_rate, max_ratio=max_ratio)
        )
    return tuple(trials)


def _fit_decay_rate(
    times: np.ndarray,
    distances: np.ndarray,
    *,
    perturb: float,
    tolerance: float,
) -> float:
    """Log-linear fit of the decaying part of the distance curve."""

    lower = tolerance * perturb
    upper = 2.0 * perturb
    mask = np.isfinite(distances) & (distances >= lower) & (distances <= upper)
    if mask.sum() < 5:
        return float("nan")
    selected_times = times[mask][:200]
    selected = distances[mask][:200]
    slope = np.polyfit(selected_times, np.log(selected), 1)[0]
    return float(-slope)


@dataclass(frozen=True)
class RecoveryConfig:
    """Settings for the one-axis recovery-time sweep."""

    axis: str = "E"
    low: float = 0.40
    high: float = 0.60
    grid: int = 9
    base_params: tuple[float, ...] = tuple(float(value) for value in BASELINE_PARAMETERS)
    dt: float = 0.01
    settle_steps: int = 3000
    perturb: float = 0.1
    tolerance: float = 0.1
    max_steps: int = 10000
    n_trials: int = 4
    initial_scale: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        if self.axis not in PARAMETER_NAMES:
            raise ValueError(
                f"axis must be one of {', '.join(PARAMETER_NAMES)}"
            )
        if not 0.0 <= self.low <= self.high <= 1.0:
            raise ValueError("recovery range must satisfy 0 <= low <= high <= 1")
        if self.grid < 2:
            raise ValueError("grid must be at least 2")
        if len(self.base_params) != len(PARAMETER_NAMES):
            raise ValueError(
                f"base_params must contain {len(PARAMETER_NAMES)} values"
            )
        if any(not 0.0 <= float(value) <= 1.0 for value in self.base_params):
            raise ValueError("base_params must lie in [0, 1]")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.settle_steps < 0:
            raise ValueError("settle_steps must be non-negative")
        if self.perturb <= 0.0:
            raise ValueError("perturb must be positive")
        if not 0.0 < self.tolerance < 1.0:
            raise ValueError("tolerance must be in (0, 1)")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.n_trials < 1:
            raise ValueError("n_trials must be at least 1")
        if self.initial_scale <= 0.0:
            raise ValueError("initial_scale must be positive")

    @property
    def values(self) -> tuple[float, ...]:
        if self.grid == 1:
            return (float(self.low),)
        step = (float(self.high) - float(self.low)) / (self.grid - 1)
        return tuple(float(self.low) + step * index for index in range(self.grid))

    def theta_at(self, value: float) -> np.ndarray:
        theta = np.asarray(self.base_params, dtype=float).copy()
        theta[PARAMETER_NAMES.index(self.axis)] = float(value)
        return theta


@dataclass(frozen=True)
class RecoveryResult:
    config: RecoveryConfig
    points: tuple[RecoveryPoint, ...]

    @property
    def n_points(self) -> int:
        return len(self.points)

    def tau_values(self) -> np.ndarray:
        values = [
            np.nan if point.tau_median is None else point.tau_median
            for point in self.points
        ]
        return np.asarray(values, dtype=float)

    def peak(self) -> RecoveryPoint | None:
        recovered = [point for point in self.points if point.tau_median is not None]
        if not recovered:
            return None
        return max(recovered, key=lambda point: point.tau_median)

    def slowing_factor(self) -> float | None:
        values = [
            point.tau_median
            for point in self.points
            if point.tau_median is not None
        ]
        if len(values) < 2:
            return None
        lowest = min(values)
        if lowest <= 0.0:
            return None
        return float(max(values) / lowest)

    def summary(self) -> dict:
        return {
            "config": {
                "axis": self.config.axis,
                "low": float(self.config.low),
                "high": float(self.config.high),
                "grid": int(self.config.grid),
                "base_params": [float(value) for value in self.config.base_params],
                "dt": float(self.config.dt),
                "settle_steps": int(self.config.settle_steps),
                "perturb": float(self.config.perturb),
                "tolerance": float(self.config.tolerance),
                "max_steps": int(self.config.max_steps),
                "n_trials": int(self.config.n_trials),
                "initial_scale": float(self.config.initial_scale),
                "seed": int(self.config.seed),
            },
            "n_points": int(self.n_points),
            "slowing_factor": self.slowing_factor(),
            "points": [point.to_dict() for point in self.points],
        }


def format_recovery(result: RecoveryResult) -> str:
    config = result.config
    lines = [
        "Critical slowing down - perturbation recovery sweep",
        "=" * 62,
        f"axis            : {config.axis}",
        f"perturbation    : {config.perturb:g}",
        f"tolerance       : {config.tolerance:g}",
        f"settle steps    : {config.settle_steps}",
        f"max steps       : {config.max_steps}",
        f"trials / point  : {config.n_trials}",
        "",
        f"  {config.axis:<6}{'tau(thr)':>10}{'tau(e-fold)':>13}"
        f"{'decay/s':>10}{'max|x|/d':>10}{'recovered':>11}",
    ]
    for point in result.points:
        tau = "  -" if point.tau_median is None else f"{point.tau_median:9.3f}"
        e_fold = (
            "  -"
            if point.e_folding_time is None
            else f"{point.e_folding_time:11.3f}"
        )
        decay = (
            "  -" if not np.isfinite(point.decay_rate) else f"{point.decay_rate:9.3f}"
        )
        lines.append(
            f"  {point.value:<6.3f}{tau:>10}{e_fold:>13}{decay:>10}"
            f"{point.max_ratio:>10.2f}"
            f"{point.n_recovered:>7}/{point.n_trials:<3}"
        )

    lines.append("")
    peak = result.peak()
    factor = result.slowing_factor()
    if peak is None:
        lines.append("No trial recovered within the step budget.")
    elif factor is None:
        lines.append(f"Longest recovery: tau={peak.tau_median:.3f} at {config.axis}={peak.value:.3f}")
    else:
        lines.append(
            f"Longest recovery : tau={peak.tau_median:.3f}"
            f" at {config.axis}={peak.value:.3f}"
        )
        lines.append(f"Slowing factor   : {factor:.2f}x (max/min recovery time)")
        lines.append(
            "A rising recovery time along the sweep is a critical-slowing-down"
        )
        lines.append(
            "warning sign: the attractor is losing resilience near a bifurcation."
        )
    lines.extend(
        [
            "",
            "tau(thr) is the time to return within tolerance * perturbation.",
            "tau(e-fold) is 1/decay rate from a log-linear fit of the distance.",
            "max|x|/d >> 1 means the kick grew (unstable or chaotic).",
            "Deterministic per trial; no noise channel is used.",
        ]
    )
    return "\n".join(lines)


def run_recovery(
    config: RecoveryConfig = RecoveryConfig(),
    *,
    dynamics: CognitiveDynamics | None = None,
    progress: ProgressCallback | None = None,
) -> RecoveryResult:
    """Sweep one axis and measure the recovery time at every value."""

    source = CognitiveDynamics() if dynamics is None else dynamics
    points: list[RecoveryPoint] = []
    values = config.values
    total = len(values)
    for index, value in enumerate(values):
        theta = config.theta_at(value)
        trials = measure_recovery(
            source,
            theta,
            dt=config.dt,
            settle_steps=config.settle_steps,
            perturb=config.perturb,
            tolerance=config.tolerance,
            max_steps=config.max_steps,
            n_trials=config.n_trials,
            initial_scale=config.initial_scale,
            seed=config.seed + 101 * index,
        )
        point = RecoveryPoint(
            axis=config.axis,
            value=float(value),
            theta=theta,
            trials=trials,
        )
        points.append(point)
        if progress is not None:
            progress(len(points), total, point)

    return RecoveryResult(config=config, points=tuple(points))


def plot_recovery(result: RecoveryResult, path: str | Path) -> Path:
    """Plot recovery time against the swept axis and save a PNG."""

    config = result.config
    values = np.asarray([point.value for point in result.points], dtype=float)
    tau = result.tau_values()
    fractions = np.asarray(
        [point.recovery_fraction for point in result.points], dtype=float
    )

    figure, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(8.5, 6.0),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [3.0, 1.0]},
    )

    tau_axis, fraction_axis = axes
    tau_axis.plot(
        values,
        tau,
        marker="o",
        markersize=5.5,
        linewidth=1.8,
        color="#1f77b4",
        label="recovery time \u03c4",
    )
    tau_axis.set_ylabel("recovery time \u03c4")
    tau_axis.set_title(
        f"Critical slowing down: recovery after perturbation \u03b4={config.perturb:g}"
    )
    tau_axis.grid(alpha=0.25)

    peak = result.peak()
    if peak is not None and np.isfinite(peak.tau_median):
        tau_axis.axvline(
            peak.value,
            color="#d62728",
            linestyle="--",
            alpha=0.6,
            label=f"peak at {config.axis}={peak.value:.2f}",
        )
    factor = result.slowing_factor()
    if factor is not None:
        tau_axis.text(
            0.98,
            0.95,
            f"slowing factor {factor:.2f}\u00d7",
            transform=tau_axis.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="#cfcfcf",
                alpha=0.95,
            ),
        )
    tau_axis.legend(loc="upper left", fontsize=8, framealpha=0.95)

    bars = fraction_axis.bar(
        values,
        fractions,
        width=0.6 * (values[1] - values[0]) if len(values) > 1 else 0.1,
        color="#2ca02c",
        alpha=0.78,
    )
    bar_labels = [
        f"{value:.2f}" if np.isfinite(value) else "" for value in fractions
    ]
    fraction_axis.bar_label(
        bars,
        labels=bar_labels,
        padding=2,
        fontsize=7.5,
        color="#2f5d2f",
    )
    fraction_axis.set_ylim(0.0, 1.16)
    fraction_axis.set_ylabel("fraction recovered")
    fraction_axis.set_xlabel(f"{config.axis} (control axis)")
    fraction_axis.grid(alpha=0.25, axis="y")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight", pad_inches=0.1)
    plt.close(figure)
    return destination
