"""Control-space phase diagrams for the true and identified dynamics.

Instead of inspecting single trajectories, this module sweeps a plane of the
control space and classifies the attracting structure at every grid point,
building the phase map

    Phi(C, E) -> regime.

By default the same analysis is run on

* the hand-configured simulator ``F``, and
* the polynomial map ``F_hat`` estimated from simulator transitions.

The two grids are then compared point by point. This turns the simulator into
a data-generating process and tests whether the estimated state space preserves
the qualitative organization of the true one. Setting
``compare_identified=False`` skips identification entirely and sweeps only the
true dynamics, which halves the cost for a fine full-range phase diagram.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib

if not os.environ.get("MPLBACKEND"):
    # Figures are written to disk; never require a GUI/Tk installation.
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

import numpy as np

from .attractors import AttractorAnalysis, analyze_attractors
from .dynamics import STATE_SIZE, CognitiveDynamics
from .params import BASELINE_PARAMETERS, PARAMETER_NAMES
from .sysid import SysIDConfig, SysIDResult, identify_dynamics

E_INDEX = PARAMETER_NAMES.index("E")
C_INDEX = PARAMETER_NAMES.index("C")

REGIME_GLYPHS = {
    "stable": ".",
    "multistable": "M",
    "chaotic": "#",
    "diverged": "!",
}

REGIME_COLORS = {
    "stable": "#2ca02c",
    "multistable": "#ff7f0e",
    "chaotic": "#d62728",
}
REGIME_CODES = {"stable": 0, "multistable": 1, "chaotic": 2}
REGIME_LABELS = ("stable", "multistable", "chaotic")

ProgressCallback = Callable[[int, int, "RegimePoint"], None]


@dataclass(frozen=True)
class RegimeMapConfig:
    """Settings for a two-axis control-space sweep."""

    e_values: tuple[float, ...] = (0.45, 0.55, 0.65, 0.75, 0.85)
    c_values: tuple[float, ...] = (0.45, 0.55, 0.65, 0.75, 0.85)
    base_params: tuple[float, ...] = tuple(float(value) for value in BASELINE_PARAMETERS)
    n_starts: int = 8
    dt: float = 0.01
    transient_steps: int = 3000
    lyapunov_steps: int = 1200
    lyapunov_starts: int = 1
    cluster_tolerance: float = 0.4
    chaos_threshold: float = 0.02
    seed: int = 42
    compare_identified: bool = True
    sysid: SysIDConfig = field(
        default_factory=lambda: SysIDConfig(n_trajectories=200, steps=100, seed=0)
    )

    def __post_init__(self) -> None:
        if len(self.e_values) < 1 or len(self.c_values) < 1:
            raise ValueError("the regime map needs at least one E and one C value")
        for name, values in (("E", self.e_values), ("C", self.c_values)):
            if any(not 0.0 <= float(value) <= 1.0 for value in values):
                raise ValueError(f"{name} values must lie in [0, 1]")
        if len(self.base_params) != len(PARAMETER_NAMES):
            raise ValueError(
                f"base_params must contain {len(PARAMETER_NAMES)} values"
            )
        if any(not 0.0 <= float(value) <= 1.0 for value in self.base_params):
            raise ValueError("base_params must lie in [0, 1]")
        if self.n_starts < 2:
            raise ValueError("n_starts must be at least 2")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.transient_steps < 0:
            raise ValueError("transient_steps must be non-negative")
        if self.lyapunov_steps <= 0:
            raise ValueError("lyapunov_steps must be positive")
        if self.lyapunov_starts < 1:
            raise ValueError("lyapunov_starts must be at least 1")
        if self.cluster_tolerance <= 0.0:
            raise ValueError("cluster_tolerance must be positive")
        if self.chaos_threshold < 0.0:
            raise ValueError("chaos_threshold must be non-negative")

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.e_values), len(self.c_values))

    def theta_at(self, e: float, c: float) -> np.ndarray:
        theta = np.asarray(self.base_params, dtype=float).copy()
        theta[E_INDEX] = float(e)
        theta[C_INDEX] = float(c)
        return theta


@dataclass(frozen=True)
class RegimePoint:
    e: float
    c: float
    theta: np.ndarray
    true: AttractorAnalysis
    estimated: AttractorAnalysis | None = None

    @property
    def same_regime(self) -> bool | None:
        if self.estimated is None:
            return None
        return self.true.regime == self.estimated.regime

    def to_dict(self) -> dict:
        return {
            "E": float(self.e),
            "C": float(self.c),
            "theta": [float(value) for value in self.theta],
            "true": self.true.to_dict(),
            "estimated": (
                None if self.estimated is None else self.estimated.to_dict()
            ),
            "same_regime": (
                None if self.same_regime is None else bool(self.same_regime)
            ),
        }


@dataclass(frozen=True)
class RegimeMapResult:
    config: RegimeMapConfig
    points: tuple[RegimePoint, ...]
    identification: SysIDResult | None = None

    def _grid(self, attribute: str, source: str) -> np.ndarray:
        grid = np.empty(self.config.shape, dtype=object)
        for row, e in enumerate(self.config.e_values):
            for column, c in enumerate(self.config.c_values):
                point = self._point(e, c)
                analysis = getattr(point, source)
                if analysis is None:
                    raise ValueError(
                        f"source {source!r} was not computed for this map"
                    )
                grid[row, column] = getattr(analysis, attribute)
        return grid

    def _point(self, e: float, c: float) -> RegimePoint:
        for point in self.points:
            if point.e == e and point.c == c:
                return point
        raise KeyError(f"no grid point for E={e}, C={c}")

    def label_grid(self, source: str = "true") -> np.ndarray:
        if source not in {"true", "estimated"}:
            raise ValueError("source must be 'true' or 'estimated'")
        return self._grid("regime", source)

    def attractor_grid(self, source: str = "true") -> np.ndarray:
        if source not in {"true", "estimated"}:
            raise ValueError("source must be 'true' or 'estimated'")
        return self._grid("n_attractors", source).astype(int)

    def lyapunov_grid(self, source: str = "true") -> np.ndarray:
        if source not in {"true", "estimated"}:
            raise ValueError("source must be 'true' or 'estimated'")
        return self._grid("lyapunov", source).astype(float)

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def n_agree(self) -> int:
        return sum(1 for point in self.points if point.same_regime is True)

    @property
    def agreement(self) -> float | None:
        if self.identification is None or not self.n_points:
            return None
        return self.n_agree / self.n_points

    def confusion(self) -> dict[tuple[str, str], int]:
        counts: dict[tuple[str, str], int] = {}
        for point in self.points:
            if point.estimated is None:
                continue
            key = (point.true.regime, point.estimated.regime)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def summary(self) -> dict:
        summary = {
            "config": {
                "e_values": [float(value) for value in self.config.e_values],
                "c_values": [float(value) for value in self.config.c_values],
                "n_starts": int(self.config.n_starts),
                "dt": float(self.config.dt),
                "transient_steps": int(self.config.transient_steps),
                "lyapunov_steps": int(self.config.lyapunov_steps),
                "lyapunov_starts": int(self.config.lyapunov_starts),
                "cluster_tolerance": float(self.config.cluster_tolerance),
                "chaos_threshold": float(self.config.chaos_threshold),
                "seed": int(self.config.seed),
                "base_params": [float(value) for value in self.config.base_params],
                "compare_identified": bool(self.config.compare_identified),
            },
            "n_points": int(self.n_points),
            "grid": [point.to_dict() for point in self.points],
        }
        if self.identification is not None:
            report = self.identification.report
            summary["identification"] = {
                "degree": report.degree,
                "n_features": report.n_features,
                "train_size": report.train_size,
                "test_size": report.test_size,
                "one_step_rmse": report.one_step_rmse,
                "one_step_r2": report.one_step_r2,
                "increment_r2": report.increment_r2,
                "rollout_rmse": report.rollout_rmse,
            }
            summary["agreement"] = float(self.agreement)
            summary["n_agree"] = int(self.n_agree)
            summary["confusion"] = [
                {
                    "true_regime": true_regime,
                    "estimated_regime": estimated_regime,
                    "count": int(count),
                }
                for (true_regime, estimated_regime), count in sorted(
                    self.confusion().items()
                )
            ]
        return summary


def _format_label_grid(
    config: RegimeMapConfig,
    values: np.ndarray,
    title: str,
) -> list[str]:
    header = "        " + " ".join(
        f"C={c:<4.2f}" for c in config.c_values
    )
    lines = [title, header]
    for row, e in enumerate(config.e_values):
        cells = " ".join(
            f"{REGIME_GLYPHS.get(str(value), '?'):^7}"
            for value in values[row]
        )
        lines.append(f"E={e:<4.2f}  {cells}")
    return lines


def format_regime_map(result: RegimeMapResult) -> str:
    config = result.config
    lines = [
        "Control-space regime map - (E, C) plane",
        "=" * 62,
        "rows: exploration E    columns: cross-module coupling C",
        "",
    ]
    lines.extend(
        _format_label_grid(config, result.label_grid("true"), "True dynamics")
    )
    lines.append("")
    if result.identification is not None:
        report = result.identification.report
        lines.extend(
            _format_label_grid(
                config, result.label_grid("estimated"), "Identified dynamics"
            )
        )
        lines.extend(
            [
                "",
                "Legend: . stable   M multistable   # chaotic",
                "",
                "Identification",
                f"  map degree      : {report.degree}",
                f"  features        : {report.n_features}",
                f"  one-step R^2    : {report.one_step_r2:.6f}",
                f"  one-step RMSE   : {report.one_step_rmse:.6f}",
                f"  increment R^2   : {report.increment_r2:.6f}",
                f"  rollout RMSE    : {report.rollout_rmse:.6f}",
                "",
                f"Regime agreement : {result.n_agree}/{result.n_points}"
                f" ({100.0 * float(result.agreement):.0f}%)",
            ]
        )
        for (true_regime, estimated_regime), count in sorted(
            result.confusion().items()
        ):
            if true_regime == estimated_regime:
                continue
            lines.append(
                f"  mismatch        : true={true_regime},"
                f" estimated={estimated_regime} ({count})"
            )
        lines.extend(
            [
                "",
                "The estimated map is fitted to simulated transitions, not to",
                "empirical brain data. Regime labels are model-relative.",
            ]
        )
    else:
        counts: dict[str, int] = {}
        for point in result.points:
            counts[point.true.regime] = counts.get(point.true.regime, 0) + 1
        total = result.n_points
        lines.extend(
            [
                "Legend: . stable   M multistable   # chaotic",
                "",
                "Regime census (true dynamics)",
            ]
        )
        for name in REGIME_LABELS:
            count = counts.get(name, 0)
            share = 100.0 * count / total if total else 0.0
            lines.append(f"  {name:<12}: {count:>4} ({share:5.1f}%)")
        lines.extend(
            [
                "",
                "Only the true dynamics were swept (identified comparison off).",
                "Regime labels are model-relative.",
            ]
        )
    return "\n".join(lines)


def _regime_code_grid(result: RegimeMapResult, source: str) -> np.ndarray:
    grid = np.asarray(result.label_grid(source), dtype=object)
    if grid.ndim != 2:
        raise ValueError("regime grid must be two-dimensional")
    return np.asarray(
        [[REGIME_CODES[str(value)] for value in row] for row in grid],
        dtype=float,
    )


def _cell_edges(values: list[float]) -> np.ndarray:
    """Return pcolormesh cell boundaries midway between adjacent coordinates."""

    coordinates = np.asarray(values, dtype=float)
    if coordinates.size == 1:
        return np.array([coordinates[0] - 0.5, coordinates[0] + 0.5])
    midpoints = 0.5 * (coordinates[:-1] + coordinates[1:])
    first = coordinates[0] - (midpoints[0] - coordinates[0])
    last = coordinates[-1] + (coordinates[-1] - midpoints[-1])
    return np.concatenate(([first], midpoints, [last]))


def plot_regime_map(result: RegimeMapResult, path: str | Path) -> Path:
    """Render the regime grid(s) as a discrete heatmap and save it.

    Two panels (true vs identified) are drawn by default. A true-only map
    renders a single panel.
    """

    true_grid = _regime_code_grid(result, "true")
    has_estimate = result.identification is not None
    estimated_grid = (
        _regime_code_grid(result, "estimated") if has_estimate else None
    )
    e_values = [float(value) for value in result.config.e_values]
    c_values = [float(value) for value in result.config.c_values]
    c_edges = _cell_edges(c_values)
    e_edges = _cell_edges(e_values)
    cmap = ListedColormap([REGIME_COLORS[name] for name in REGIME_LABELS])
    norm = BoundaryNorm(np.arange(-0.5, len(REGIME_LABELS), 1.0), cmap.N)

    if has_estimate:
        figure, axes = plt.subplots(
            nrows=1,
            ncols=2,
            figsize=(11.5, 4.8),
            constrained_layout=True,
            sharey=True,
        )
        agreement = (
            f" ({100.0 * float(result.agreement):.0f}% agreement)"
            if result.agreement is not None
            else ""
        )
        panels = [
            (axes[0], true_grid, "True dynamics"),
            (axes[1], estimated_grid, f"Identified dynamics{agreement}"),
        ]
    else:
        figure, single_axis = plt.subplots(
            nrows=1,
            ncols=1,
            figsize=(6.8, 5.2),
            constrained_layout=True,
        )
        axes = single_axis
        panels = [(single_axis, true_grid, "True dynamics")]

    image = None
    for panel_index, (ax, grid, title) in enumerate(panels):
        image = ax.pcolormesh(
            c_edges,
            e_edges,
            grid,
            cmap=cmap,
            norm=norm,
            shading="flat",
            edgecolors="white",
            linewidth=0.5,
        )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Cross-module coupling $C$")
        if not has_estimate or panel_index == 0:
            ax.set_ylabel("Exploration $E$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlim(c_edges[0], c_edges[-1])
        ax.set_ylim(e_edges[0], e_edges[-1])
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=8.5)

    assert image is not None
    colorbar = figure.colorbar(
        image,
        ax=axes,
        ticks=list(range(len(REGIME_LABELS))),
        fraction=0.04 if has_estimate else 0.055,
        pad=0.02,
        shrink=0.9,
    )
    colorbar.ax.set_yticklabels([label.capitalize() for label in REGIME_LABELS])
    colorbar.ax.tick_params(labelsize=8.5)
    colorbar.set_label("Attractor regime", fontsize=9)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight", pad_inches=0.08)
    plt.close(figure)
    return destination


def run_regime_map(
    config: RegimeMapConfig = RegimeMapConfig(),
    *,
    dynamics: CognitiveDynamics | None = None,
    progress: ProgressCallback | None = None,
) -> RegimeMapResult:
    """Identify the dynamics (unless disabled), then sweep the ``(E, C)`` plane."""

    source = CognitiveDynamics() if dynamics is None else dynamics
    identification = (
        identify_dynamics(config.sysid, dynamics=source)
        if config.compare_identified
        else None
    )
    control = np.asarray(config.base_params, dtype=float)
    if len(control) != len(PARAMETER_NAMES):
        raise ValueError("base_params has the wrong length")

    shared_initials = np.random.default_rng(config.seed).normal(
        0.0, 1.0, size=(config.n_starts, STATE_SIZE)
    )

    points: list[RegimePoint] = []
    total = config.shape[0] * config.shape[1]
    for row, e in enumerate(config.e_values):
        for column, c in enumerate(config.c_values):
            theta = config.theta_at(e, c)
            point_seed = config.seed + 1000 * (row * config.shape[1] + column)
            true_analysis = analyze_attractors(
                source,
                theta,
                initial_states=shared_initials,
                seed=point_seed,
                dt=config.dt,
                transient_steps=config.transient_steps,
                lyapunov_steps=config.lyapunov_steps,
                lyapunov_starts=config.lyapunov_starts,
                cluster_tolerance=config.cluster_tolerance,
                chaos_threshold=config.chaos_threshold,
            )
            estimated_analysis = None
            if identification is not None:
                estimated_analysis = analyze_attractors(
                    identification.model,
                    theta,
                    initial_states=shared_initials,
                    seed=point_seed + 1,
                    dt=config.dt,
                    transient_steps=config.transient_steps,
                    lyapunov_steps=config.lyapunov_steps,
                    lyapunov_starts=config.lyapunov_starts,
                    cluster_tolerance=config.cluster_tolerance,
                    chaos_threshold=config.chaos_threshold,
                )
            point = RegimePoint(
                e=float(e),
                c=float(c),
                theta=theta,
                true=true_analysis,
                estimated=estimated_analysis,
            )
            points.append(point)
            if progress is not None:
                progress(len(points), total, point)

    return RegimeMapResult(
        config=config,
        points=tuple(points),
        identification=identification,
    )
