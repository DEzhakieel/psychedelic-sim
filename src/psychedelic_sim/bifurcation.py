"""Bifurcation diagram: one control axis against an attractor observable.

Choose one control axis (default ``C``) and one scalar observable of the
attractor state, then sweep the axis, settle several initial conditions, and
record the observable over a sampling window at every parameter value. The
scatter of (axis value, observable) is the classical bifurcation diagram:

* a single point per parameter value -> stable fixed point,
* repeated bands -> periodic orbit,
* a spread cloud -> chaotic or strongly oscillating attractor,
* multiple well-separated levels -> multistability.

The state is integrated as a batch across branches, so the sweep is cheap. No
noise channel is used: this is the deterministic vector field.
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
from .params import (
    BASELINE_PARAMETERS,
    PARAMETER_NAMES,
    PROCESS_NAMES,
)

OBSERVABLES: tuple[str, ...] = ("mean", "norm", *PROCESS_NAMES)

ProgressCallback = Callable[[int, int, "BifurcationSlice"], None]


def observable_value(state: np.ndarray, observable: str) -> np.ndarray:
    """Reduce one state (or a batch of states) to a scalar observable."""

    values = np.asarray(state, dtype=float)
    if observable == "mean":
        return values.mean(axis=-1)
    if observable == "norm":
        return np.linalg.norm(values, axis=-1)
    if observable not in PROCESS_NAMES:
        raise ValueError(
            f"unknown observable {observable!r}; choose from {', '.join(OBSERVABLES)}"
        )
    return values[..., PROCESS_NAMES.index(observable)]


@dataclass(frozen=True)
class BifurcationConfig:
    """Settings for a one-axis bifurcation sweep."""

    axis: str = "C"
    low: float = 0.05
    high: float = 0.90
    grid: int = 40
    observable: str = "S"
    base_params: tuple[float, ...] = tuple(float(value) for value in BASELINE_PARAMETERS)
    dt: float = 0.01
    settle_steps: int = 4000
    samples: int = 120
    sample_every: int = 5
    branches: int = 4
    initial_scale: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        if self.axis not in PARAMETER_NAMES:
            raise ValueError(
                f"axis must be one of {', '.join(PARAMETER_NAMES)}"
            )
        if not 0.0 <= self.low <= self.high <= 1.0:
            raise ValueError("bifurcation range must satisfy 0 <= low <= high <= 1")
        if self.grid < 2:
            raise ValueError("grid must be at least 2")
        if self.observable not in OBSERVABLES:
            raise ValueError(
                f"observable must be one of {', '.join(OBSERVABLES)}"
            )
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
        if self.samples < 1:
            raise ValueError("samples must be positive")
        if self.sample_every < 1:
            raise ValueError("sample_every must be positive")
        if self.branches < 1:
            raise ValueError("branches must be at least 1")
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
class BifurcationSlice:
    """Sampled observable values at one value of the swept axis."""

    value: float
    theta: np.ndarray
    observables: np.ndarray

    @property
    def y_min(self) -> float:
        return float(np.min(self.observables))

    @property
    def y_max(self) -> float:
        return float(np.max(self.observables))

    @property
    def y_median(self) -> float:
        return float(np.median(self.observables))

    @property
    def spread(self) -> float:
        return self.y_max - self.y_min

    def to_dict(self) -> dict:
        return {
            "value": float(self.value),
            "theta": [float(value) for value in self.theta],
            "observables": [
                [float(value) for value in row] for row in self.observables
            ],
            "y_min": float(self.y_min),
            "y_max": float(self.y_max),
            "y_median": float(self.y_median),
            "spread": float(self.spread),
        }


@dataclass(frozen=True)
class BifurcationResult:
    config: BifurcationConfig
    slices: tuple[BifurcationSlice, ...]

    @property
    def n_slices(self) -> int:
        return len(self.slices)

    def summary(self) -> dict:
        return {
            "config": {
                "axis": self.config.axis,
                "low": float(self.config.low),
                "high": float(self.config.high),
                "grid": int(self.config.grid),
                "observable": self.config.observable,
                "base_params": [float(value) for value in self.config.base_params],
                "dt": float(self.config.dt),
                "settle_steps": int(self.config.settle_steps),
                "samples": int(self.config.samples),
                "sample_every": int(self.config.sample_every),
                "branches": int(self.config.branches),
                "initial_scale": float(self.config.initial_scale),
                "seed": int(self.config.seed),
            },
            "n_slices": int(self.n_slices),
            "slices": [item.to_dict() for item in self.slices],
        }


def format_bifurcation(result: BifurcationResult) -> str:
    config = result.config
    lines = [
        "Bifurcation diagram - attractor observable vs control axis",
        "=" * 62,
        f"axis            : {config.axis}",
        f"observable      : {config.observable}",
        f"branches        : {config.branches}",
        f"settle steps    : {config.settle_steps}",
        f"samples         : {config.samples} every {config.sample_every} steps",
        "",
        f"  {config.axis:<6}{'y_min':>10}{'y_median':>11}"
        f"{'y_max':>10}{'spread':>10}",
    ]
    for item in result.slices:
        lines.append(
            f"  {item.value:<6.3f}{item.y_min:>10.4f}{item.y_median:>11.4f}"
            f"{item.y_max:>10.4f}{item.spread:>10.4f}"
        )
    spreads = [item.spread for item in result.slices]
    if spreads:
        widest = max(result.slices, key=lambda item: item.spread)
        lines.extend(
            [
                "",
                f"Widest spread   : {widest.spread:.4f}"
                f" at {config.axis}={widest.value:.3f}",
                "A point-like trace is a fixed point; bands are periodic orbits;",
                "a broad cloud is chaotic; separated levels are multistability.",
            ]
        )
    return "\n".join(lines)


def run_bifurcation(
    config: BifurcationConfig = BifurcationConfig(),
    *,
    dynamics: CognitiveDynamics | None = None,
    progress: ProgressCallback | None = None,
) -> BifurcationResult:
    """Sweep one axis and record the observable at every value."""

    source = CognitiveDynamics() if dynamics is None else dynamics
    sampler = np.random.default_rng(config.seed)
    initials = sampler.normal(
        0.0, config.initial_scale, size=(config.branches, STATE_SIZE)
    )

    slices: list[BifurcationSlice] = []
    values = config.values
    total = len(values)
    for value in values:
        theta = config.theta_at(value)
        settled = source.integrate(
            initials, theta, dt=config.dt, steps=config.settle_steps
        )
        recorded = np.empty((config.branches, config.samples), dtype=float)
        for sample in range(config.samples):
            for _ in range(config.sample_every):
                settled = source.rk4_step(settled, theta, config.dt, rng=None)
            recorded[:, sample] = observable_value(settled, config.observable)

        item = BifurcationSlice(
            value=float(value),
            theta=theta,
            observables=recorded,
        )
        slices.append(item)
        if progress is not None:
            progress(len(slices), total, item)

    return BifurcationResult(config=config, slices=tuple(slices))


def plot_bifurcation(result: BifurcationResult, path: str | Path) -> Path:
    """Scatter the attractor observable against the swept axis."""

    config = result.config
    values = np.asarray([item.value for item in result.slices], dtype=float)
    grid = np.concatenate(
        [item.observables.reshape(-1) for item in result.slices]
    )
    repeated = np.repeat(
        values, [item.observables.size for item in result.slices]
    )
    medians = np.asarray(
        [item.y_median for item in result.slices], dtype=float
    )

    figure, ax = plt.subplots(figsize=(9.0, 5.5), constrained_layout=True)
    ax.scatter(repeated, grid, s=3, alpha=0.55, color="#1f77b4", rasterized=True)
    ax.plot(
        values,
        medians,
        color="#d62728",
        linewidth=1.0,
        alpha=0.8,
        label="median",
    )
    ax.set_xlabel(f"{config.axis} (control axis)")
    ax.set_ylabel(f"attractor observable: {config.observable}")
    ax.set_title(
        f"Bifurcation diagram: {config.observable} vs {config.axis}"
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination
