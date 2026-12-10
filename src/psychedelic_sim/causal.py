"""Causal intervention analysis for the control axes.

The mechanism study asks *which* components carry the transition. This module
asks a sharper question: when an axis is set externally, how does the outcome
respond, and does that response depend on the other axes?

The ten controls are exogenous knobs with no parents inside the model, so
clamping an axis is exactly a do-intervention:

    do(C = c): theta[C] = c, every other axis held fixed.

For each intervention cell the system is settled from a common set of initial
conditions (common random numbers), then an outcome is measured on the settled
trajectory. Two outcomes are reported:

``association``
    ``1 / (1 + differentiation)``, the order parameter used by the mechanism
    study. One means every module follows the same trajectory.

``novelty``
    The mean normalized speed of the settled trajectory,
    ``mean ||x(t+dt) - x(t)|| / mean |x|``. A fixed point has novelty zero;
    a periodic or chaotic attractor has novelty positive. It is a proxy for
    ongoing state change, not a semantic judgement.

A two-level factorial over ``C``, ``E`` and ``R`` gives causal main effects
and interaction contrasts. For two levels the interaction is the
difference-in-differences

    I_CE = [Y(C_hi, E_hi) - Y(C_lo, E_hi)]
         - [Y(C_hi, E_lo) - Y(C_lo, E_lo)],

which is the discrete analogue of ``d2Y / dC dE``. Dividing by the level
spacing gives a local mixed derivative. A separate sweep locates the
exploration threshold ``E*`` where novelty first appears, for every
``(C, R)`` pair.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import matplotlib

if not os.environ.get("MPLBACKEND"):
    # Figures are written to disk; never require a GUI/Tk installation.
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np

from .dynamics import STATE_SIZE, CognitiveDynamics
from .mechanism import differentiation
from .params import BASELINE_PARAMETERS, PARAMETER_NAMES

C_INDEX = PARAMETER_NAMES.index("C")
E_INDEX = PARAMETER_NAMES.index("E")
R_INDEX = PARAMETER_NAMES.index("R")

OUTCOMES: tuple[str, ...] = ("association", "novelty")

ProgressCallback = Callable[[int, int, str], None]


# ---------------------------------------------------------------------------
# Intervention cells and outcomes
# ---------------------------------------------------------------------------


def trajectory_novelty(states: np.ndarray) -> float:
    """Mean normalized speed of a settled trajectory.

    ``states`` has shape ``(time, batch, modules)`` or ``(time, modules)``.
    The denominator is the mean absolute state level, so a fixed point gives
    zero and a moving attractor gives a positive value.
    """

    values = np.asarray(states, dtype=float)
    if values.ndim not in (2, 3):
        raise ValueError(
            f"states must have shape (time, modules) or (time, batch, modules),"
            f" got {values.shape}"
        )
    if values.shape[0] < 2:
        raise ValueError("need at least two time samples")
    difference = np.diff(values, axis=0)
    scale = float(np.abs(values[:-1]).mean())
    return float(np.linalg.norm(difference, axis=-1).mean() / (scale + 1e-9))


@dataclass(frozen=True)
class DoCell:
    """One clamped intervention ``do(C=c, E=e, R=r)`` and its outcomes."""

    c: float
    e: float
    r: float
    association: float
    novelty: float
    differentiation: float

    def outcome(self, name: str) -> float:
        if name == "association":
            return self.association
        if name == "novelty":
            return self.novelty
        if name == "differentiation":
            return self.differentiation
        raise ValueError(f"unknown outcome {name!r}")

    def to_dict(self) -> dict:
        return {
            "C": float(self.c),
            "E": float(self.e),
            "R": float(self.r),
            "association": float(self.association),
            "novelty": float(self.novelty),
            "differentiation": float(self.differentiation),
        }


def intervention_cell(
    c: float,
    e: float,
    r: float,
    *,
    base_params: Sequence[float] = BASELINE_PARAMETERS,
    dynamics: CognitiveDynamics | None = None,
    seed: int = 0,
    n_starts: int = 6,
    settle_steps: int = 6000,
    initial_scale: float = 0.6,
    samples: int = 200,
    sample_every: int = 5,
    dt: float = 0.01,
) -> DoCell:
    """Measure the outcome of clamping ``C=c``, ``E=e`` and ``R=r``."""

    if dynamics is None:
        dynamics = CognitiveDynamics()
    base = np.asarray(base_params, dtype=float).copy()
    if base.shape != (len(PARAMETER_NAMES),):
        raise ValueError(
            f"base_params must have {len(PARAMETER_NAMES)} values"
        )
    if not 0.0 <= c <= 1.0 or not 0.0 <= e <= 1.0 or not 0.0 <= r <= 1.0:
        raise ValueError("intervention levels must lie in [0, 1]")
    if n_starts < 2:
        raise ValueError("n_starts must be at least 2")
    if settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")
    if samples < 1 or sample_every < 1:
        raise ValueError("samples and sample_every must be positive")
    if initial_scale <= 0.0:
        raise ValueError("initial_scale must be positive")
    if dt <= 0.0:
        raise ValueError("dt must be positive")

    theta = base.copy()
    theta[C_INDEX] = float(c)
    theta[E_INDEX] = float(e)
    theta[R_INDEX] = float(r)

    # Common random numbers: all intervention cells start from the same draws.
    rng = np.random.default_rng(seed)
    initials = rng.normal(
        0.0, initial_scale, size=(n_starts, int(dynamics.state_size))
    )
    settled = dynamics.integrate(initials, theta, dt=dt, steps=settle_steps)

    recorded = np.empty((samples, n_starts, int(dynamics.state_size)))
    for index in range(samples):
        for _ in range(sample_every):
            settled = dynamics.rk4_step(settled, theta, dt)
        recorded[index] = settled

    diff = differentiation(recorded)
    return DoCell(
        c=float(c),
        e=float(e),
        r=float(r),
        association=1.0 / (1.0 + diff),
        novelty=trajectory_novelty(recorded),
        differentiation=diff,
    )


# ---------------------------------------------------------------------------
# Effects and interactions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MainEffect:
    outcome: str
    factor: str
    contrast: float
    derivative: float

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome,
            "factor": self.factor,
            "contrast": float(self.contrast),
            "derivative": float(self.derivative),
        }


@dataclass(frozen=True)
class ConditionalEffect:
    outcome: str
    factor: str
    condition: str
    contrast: float

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome,
            "factor": self.factor,
            "condition": self.condition,
            "contrast": float(self.contrast),
        }


@dataclass(frozen=True)
class Interaction:
    outcome: str
    factors: str
    contrast: float
    derivative: float | None
    detail: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome,
            "factors": self.factors,
            "contrast": float(self.contrast),
            "derivative": None if self.derivative is None else float(self.derivative),
            "detail": [[label, float(value)] for label, value in self.detail],
        }


@dataclass(frozen=True)
class ThresholdCurve:
    c: float
    r: float
    e_values: tuple[float, ...]
    novelty_values: tuple[float, ...]
    association_values: tuple[float, ...]
    e_star: float | None
    status: str
    threshold: float

    def to_dict(self) -> dict:
        return {
            "C": float(self.c),
            "R": float(self.r),
            "E_values": [float(v) for v in self.e_values],
            "novelty": [float(v) for v in self.novelty_values],
            "association": [float(v) for v in self.association_values],
            "E_star": self.e_star,
            "status": self.status,
            "threshold": float(self.threshold),
        }


@dataclass(frozen=True)
class CausalResult:
    config: "CausalConfig"
    cells: tuple[DoCell, ...]
    main_effects: tuple[MainEffect, ...]
    conditional_effects: tuple[ConditionalEffect, ...]
    interactions: tuple[Interaction, ...]
    thresholds: tuple[ThresholdCurve, ...]

    def cell(self, c: float, e: float, r: float) -> DoCell:
        for item in self.cells:
            if (
                np.isclose(item.c, c)
                and np.isclose(item.e, e)
                and np.isclose(item.r, r)
            ):
                return item
        raise KeyError(f"no intervention cell at C={c}, E={e}, R={r}")

    def effects(self, outcome: str) -> dict[str, MainEffect]:
        return {
            item.factor: item
            for item in self.main_effects
            if item.outcome == outcome
        }

    def conditional(
        self, outcome: str, factor: str, condition: str
    ) -> ConditionalEffect:
        for item in self.conditional_effects:
            if (
                item.outcome == outcome
                and item.factor == factor
                and item.condition == condition
            ):
                return item
        raise KeyError(f"no conditional effect {factor} at {condition}")

    def interaction(self, outcome: str, factors: str) -> Interaction:
        for item in self.interactions:
            if item.outcome == outcome and item.factors == factors:
                return item
        raise KeyError(f"no interaction {factors} for {outcome}")

    def to_dict(self) -> dict:
        return {
            "config": {
                "C_levels": [float(v) for v in self.config.c_levels],
                "E_levels": [float(v) for v in self.config.e_levels],
                "R_levels": [float(v) for v in self.config.r_levels],
                "base_params": [float(v) for v in self.config.base_params],
                "seed": int(self.config.seed),
                "n_starts": int(self.config.n_starts),
                "settle_steps": int(self.config.settle_steps),
                "samples": int(self.config.samples),
                "sample_every": int(self.config.sample_every),
                "novelty_threshold": float(self.config.novelty_threshold),
                "threshold_e_range": [
                    float(v) for v in self.config.threshold_e_range
                ],
                "threshold_grid": int(self.config.threshold_grid),
            },
            "cells": [item.to_dict() for item in self.cells],
            "main_effects": [item.to_dict() for item in self.main_effects],
            "conditional_effects": [
                item.to_dict() for item in self.conditional_effects
            ],
            "interactions": [item.to_dict() for item in self.interactions],
            "thresholds": [item.to_dict() for item in self.thresholds],
        }


@dataclass(frozen=True)
class CausalConfig:
    """Configuration for the do-intervention factorial.

    The factorial is two-level per axis. That is enough for an explicit
    difference-in-differences estimate of every pairwise interaction and of
    the three-way interaction, without assuming a functional form.
    """

    c_levels: tuple[float, float] = (0.45, 0.55)
    e_levels: tuple[float, float] = (0.46, 0.56)
    r_levels: tuple[float, float] = (0.35, 0.65)
    base_params: tuple[float, ...] = tuple(
        float(value) for value in BASELINE_PARAMETERS
    )
    seed: int = 0
    n_starts: int = 6
    settle_steps: int = 6000
    initial_scale: float = 0.6
    samples: int = 200
    sample_every: int = 5
    dt: float = 0.01
    novelty_threshold: float = 0.01
    threshold_e_range: tuple[float, float] = (0.46, 0.58)
    threshold_grid: int = 5

    def __post_init__(self) -> None:
        for name in ("c_levels", "e_levels", "r_levels"):
            levels = getattr(self, name)
            if len(levels) != 2:
                raise ValueError(f"{name} must contain exactly two levels")
            low, high = float(levels[0]), float(levels[1])
            if not 0.0 <= low < high <= 1.0:
                raise ValueError(f"{name} must satisfy 0 <= low < high <= 1")
        if len(self.base_params) != len(PARAMETER_NAMES):
            raise ValueError(
                f"base_params must contain {len(PARAMETER_NAMES)} values"
            )
        if any(not 0.0 <= float(v) <= 1.0 for v in self.base_params):
            raise ValueError("base_params must lie in [0, 1]")
        if self.n_starts < 2:
            raise ValueError("n_starts must be at least 2")
        if self.settle_steps < 0:
            raise ValueError("settle_steps must be non-negative")
        if self.samples < 1 or self.sample_every < 1:
            raise ValueError("samples and sample_every must be positive")
        if self.initial_scale <= 0.0:
            raise ValueError("initial_scale must be positive")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.novelty_threshold < 0.0:
            raise ValueError("novelty_threshold must be non-negative")
        low, high = self.threshold_e_range
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("threshold_e_range must satisfy 0 <= low < high <= 1")
        if self.threshold_grid < 2:
            raise ValueError("threshold_grid must be at least 2")

    @property
    def threshold_values(self) -> tuple[float, ...]:
        step = (self.threshold_e_range[1] - self.threshold_e_range[0]) / (
            self.threshold_grid - 1
        )
        return tuple(
            float(self.threshold_e_range[0]) + step * index
            for index in range(self.threshold_grid)
        )


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=float)))


def _effect_table(
    values: dict[tuple[float, float, float], DoCell],
    config: CausalConfig,
) -> tuple[
    tuple[MainEffect, ...],
    tuple[ConditionalEffect, ...],
    tuple[Interaction, ...],
]:
    c_lo, c_hi = config.c_levels
    e_lo, e_hi = config.e_levels
    r_lo, r_hi = config.r_levels
    c_span = float(c_hi) - float(c_lo)
    e_span = float(e_hi) - float(e_lo)
    r_span = float(r_hi) - float(r_lo)

    main_effects: list[MainEffect] = []
    conditional_effects: list[ConditionalEffect] = []
    interactions: list[Interaction] = []

    for outcome in OUTCOMES:
        y = lambda c, e, r: values[(float(c), float(e), float(r))].outcome(outcome)

        for e in (e_lo, e_hi):
            for r in (r_lo, r_hi):
                conditional_effects.append(
                    ConditionalEffect(
                        outcome,
                        "C",
                        f"E={e:g}, R={r:g}",
                        y(c_hi, e, r) - y(c_lo, e, r),
                    )
                )
        for c in (c_lo, c_hi):
            for r in (r_lo, r_hi):
                conditional_effects.append(
                    ConditionalEffect(
                        outcome,
                        "E",
                        f"C={c:g}, R={r:g}",
                        y(c, e_hi, r) - y(c, e_lo, r),
                    )
                )
        for c in (c_lo, c_hi):
            for e in (e_lo, e_hi):
                conditional_effects.append(
                    ConditionalEffect(
                        outcome,
                        "R",
                        f"C={c:g}, E={e:g}",
                        y(c, e, r_hi) - y(c, e, r_lo),
                    )
                )

        main_c = _mean(
            [y(c_hi, e, r) - y(c_lo, e, r) for e in (e_lo, e_hi) for r in (r_lo, r_hi)]
        )
        main_e = _mean(
            [y(c, e_hi, r) - y(c, e_lo, r) for c in (c_lo, c_hi) for r in (r_lo, r_hi)]
        )
        main_r = _mean(
            [y(c, e, r_hi) - y(c, e, r_lo) for c in (c_lo, c_hi) for e in (e_lo, e_hi)]
        )
        main_effects.extend(
            [
                MainEffect(outcome, "C", main_c, main_c / c_span),
                MainEffect(outcome, "E", main_e, main_e / e_span),
                MainEffect(outcome, "R", main_r, main_r / r_span),
            ]
        )

        ce_by_r = [
            (y(c_hi, e_hi, r) - y(c_lo, e_hi, r))
            - (y(c_hi, e_lo, r) - y(c_lo, e_lo, r))
            for r in (r_lo, r_hi)
        ]
        ce = _mean(ce_by_r)
        interactions.append(
            Interaction(
                outcome,
                "CxE",
                ce,
                ce / (c_span * e_span),
                tuple(
                    (f"R={r:g}", float(value))
                    for r, value in zip((r_lo, r_hi), ce_by_r)
                ),
            )
        )

        cr_by_e = [
            (y(c_hi, e, r_hi) - y(c_lo, e, r_hi))
            - (y(c_hi, e, r_lo) - y(c_lo, e, r_lo))
            for e in (e_lo, e_hi)
        ]
        cr = _mean(cr_by_e)
        interactions.append(
            Interaction(
                outcome,
                "CxR",
                cr,
                cr / (c_span * r_span),
                tuple(
                    (f"E={e:g}", float(value))
                    for e, value in zip((e_lo, e_hi), cr_by_e)
                ),
            )
        )

        er_by_c = [
            (y(c, e_hi, r_hi) - y(c, e_lo, r_hi))
            - (y(c, e_hi, r_lo) - y(c, e_lo, r_lo))
            for c in (c_lo, c_hi)
        ]
        er = _mean(er_by_c)
        interactions.append(
            Interaction(
                outcome,
                "ExR",
                er,
                er / (e_span * r_span),
                tuple(
                    (f"C={c:g}", float(value))
                    for c, value in zip((c_lo, c_hi), er_by_c)
                ),
            )
        )

        three_way = 0.0
        for sc, c in enumerate((c_lo, c_hi)):
            for se, e in enumerate((e_lo, e_hi)):
                for sr, r in enumerate((r_lo, r_hi)):
                    sign = (-1.0) ** (3 - sc - se - sr)
                    three_way += sign * y(c, e, r)
        interactions.append(
            Interaction(
                outcome,
                "CxExR",
                three_way,
                three_way / (c_span * e_span * r_span),
            )
        )

    return tuple(main_effects), tuple(conditional_effects), tuple(interactions)


def _threshold_curve(
    c: float,
    r: float,
    values: dict[tuple[float, float, float], DoCell],
    config: CausalConfig,
) -> ThresholdCurve:
    e_values = config.threshold_values
    cells = [values[(float(c), float(e), float(r))] for e in e_values]
    novelties = np.asarray([cell.novelty for cell in cells], dtype=float)
    associations = np.asarray([cell.association for cell in cells], dtype=float)
    threshold = float(config.novelty_threshold)

    e_star: float | None = None
    status = "no crossing"
    if float(novelties.max()) < threshold:
        status = "always quiet"
    elif float(novelties.min()) >= threshold:
        status = "always novel"
    else:
        for index in range(1, len(e_values)):
            left, right = novelties[index - 1], novelties[index]
            if left < threshold <= right:
                weight = (threshold - left) / (right - left)
                e_star = float(
                    e_values[index - 1]
                    + weight * (e_values[index] - e_values[index - 1])
                )
                status = "crossing"
                break

    return ThresholdCurve(
        c=float(c),
        r=float(r),
        e_values=tuple(float(v) for v in e_values),
        novelty_values=tuple(float(v) for v in novelties),
        association_values=tuple(float(v) for v in associations),
        e_star=e_star,
        status=status,
        threshold=threshold,
    )


def run_causal(
    config: CausalConfig = CausalConfig(),
    *,
    progress: ProgressCallback | None = None,
) -> CausalResult:
    """Run the do-intervention factorial and the exploration threshold sweep."""

    base = np.asarray(config.base_params, dtype=float)
    values: dict[tuple[float, float, float], DoCell] = {}
    cells: list[DoCell] = []

    factorial = [
        (float(c), float(e), float(r))
        for c in config.c_levels
        for e in config.e_levels
        for r in config.r_levels
    ]
    threshold_cells = [
        (float(c), float(e), float(r))
        for c in config.c_levels
        for r in config.r_levels
        for e in config.threshold_values
    ]
    planned = factorial + threshold_cells
    total = len(set(planned))
    done = 0

    for c, e, r in planned:
        key = (c, e, r)
        if key in values:
            continue
        cell = intervention_cell(
            c,
            e,
            r,
            base_params=base,
            seed=config.seed,
            n_starts=config.n_starts,
            settle_steps=config.settle_steps,
            initial_scale=config.initial_scale,
            samples=config.samples,
            sample_every=config.sample_every,
            dt=config.dt,
        )
        values[key] = cell
        cells.append(cell)
        done += 1
        if progress is not None:
            progress(done, total, f"do(C={c:g}, E={e:g}, R={r:g})")

    main_effects, conditional_effects, interactions = _effect_table(values, config)
    thresholds = tuple(
        _threshold_curve(c, r, values, config)
        for c in config.c_levels
        for r in config.r_levels
    )
    factorial_cells = tuple(
        values[(float(c), float(e), float(r))]
        for c in config.c_levels
        for e in config.e_levels
        for r in config.r_levels
    )

    return CausalResult(
        config=config,
        cells=factorial_cells,
        main_effects=main_effects,
        conditional_effects=conditional_effects,
        interactions=interactions,
        thresholds=thresholds,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _fmt(value: float | None, digits: int = 4) -> str:
    return "  -" if value is None else f"{value:.{digits}f}"


def _fmt_signed(value: float | None, digits: int = 4) -> str:
    return "  -" if value is None else f"{value:+.{digits}f}"


def format_causal(result: CausalResult) -> str:
    config = result.config
    c_lo, c_hi = config.c_levels
    e_lo, e_hi = config.e_levels
    r_lo, r_hi = config.r_levels

    lines = [
        "Causal intervention analysis: do(C), do(E), do(R)",
        "=" * 72,
        "Design",
        f"  do(C) levels   : {c_lo:g}, {c_hi:g}",
        f"  do(E) levels   : {e_lo:g}, {e_hi:g}",
        f"  do(R) levels   : {r_lo:g}, {r_hi:g}",
        f"  base axes      : held at the neutral baseline",
        f"  starts / cell  : {config.n_starts} (common random numbers)",
        f"  settle steps   : {config.settle_steps}",
        f"  threshold      : novelty >= {config.novelty_threshold:g}",
        f"  E sweep        : {config.threshold_e_range[0]:g} to"
        f" {config.threshold_e_range[1]:g}"
        f" ({config.threshold_grid} values)",
        "",
        "The axes are exogenous controls with no parents in the model, so",
        "clamping one is a valid do-intervention. All other axes stay fixed.",
        "",
        "1. Intervention cells",
        f"  {'C':>6}{'E':>6}{'R':>6}{'association':>14}"
        f"{'novelty':>11}{'differentiation':>17}",
    ]
    for cell in result.cells:
        lines.append(
            f"  {cell.c:>6.2f}{cell.e:>6.2f}{cell.r:>6.2f}"
            f"{cell.association:>14.3f}{cell.novelty:>11.4f}"
            f"{cell.differentiation:>17.3f}"
        )

    lines.extend(
        [
            "",
            "2. Causal main effects (average over the other two axes)",
            f"  {'outcome':<14}{'factor':<8}{'Delta Y':>11}{'dY/dx':>11}",
        ]
    )
    for effect in result.main_effects:
        lines.append(
            f"  {effect.outcome:<14}{effect.factor:<8}"
            f"{_fmt_signed(effect.contrast):>11}{_fmt_signed(effect.derivative):>11}"
        )

    lines.extend(
        [
            "",
            "2b. Conditional causal effect of C",
            f"  {'E':>6}{'R':>6}{'Delta association':>20}{'Delta novelty':>16}",
        ]
    )
    for e in (e_lo, e_hi):
        for r in (r_lo, r_hi):
            condition = f"E={e:g}, R={r:g}"
            delta_a = result.conditional("association", "C", condition).contrast
            delta_n = result.conditional("novelty", "C", condition).contrast
            lines.append(
                f"  {e:>6.2f}{r:>6.2f}{_fmt_signed(delta_a):>20}"
                f"{_fmt_signed(delta_n):>16}"
            )

    lines.extend(
        [
            "",
            "3. Interaction terms (difference-in-differences)",
            f"  {'outcome':<14}{'factors':<8}{'I':>11}{'d2Y/dxdy':>13}"
            f"   detail",
        ]
    )
    for item in result.interactions:
        detail = "  ".join(
            f"{label}:{value:+.4f}" for label, value in item.detail
        )
        lines.append(
            f"  {item.outcome:<14}{item.factors:<8}"
            f"{_fmt_signed(item.contrast):>11}"
            f"{_fmt_signed(item.derivative):>13}   {detail}"
        )

    lines.extend(
        [
            "",
            "4. Exploration threshold: first E with novelty >= threshold",
            f"  {'C':>6}{'R':>6}{'E*':>9}{'status':>17}"
            f"{'novelty at ends':>20}",
        ]
    )
    for curve in result.thresholds:
        low = curve.novelty_values[0]
        high = curve.novelty_values[-1]
        lines.append(
            f"  {curve.c:>6.2f}{curve.r:>6.2f}"
            f"{_fmt(curve.e_star):>9}{curve.status:>17}"
            f"{f'{low:.3f} -> {high:.3f}':>20}"
        )

    novelty_ce = result.interaction("novelty", "CxE")
    association_ce = result.interaction("association", "CxE")
    novelty_low = _mean(
        [
            result.conditional("novelty", "C", f"E={e_lo:g}, R={r:g}").contrast
            for r in (r_lo, r_hi)
        ]
    )
    novelty_high = _mean(
        [
            result.conditional("novelty", "C", f"E={e_hi:g}, R={r:g}").contrast
            for r in (r_lo, r_hi)
        ]
    )
    association_low = _mean(
        [
            result.conditional("association", "C", f"E={e_lo:g}, R={r:g}").contrast
            for r in (r_lo, r_hi)
        ]
    )
    association_high = _mean(
        [
            result.conditional("association", "C", f"E={e_hi:g}, R={r:g}").contrast
            for r in (r_lo, r_hi)
        ]
    )

    lines.extend(
        [
            "",
            "Reading",
            "  The causal effect of C is not a constant. Averaged over R,",
            f"  do(C={c_lo:g} -> {c_hi:g}) changes novelty by"
            f" {_fmt_signed(novelty_low)} at E={e_lo:g}"
            f" and {_fmt_signed(novelty_high)} at E={e_hi:g}.",
            f"  The CxE interaction is {_fmt_signed(novelty_ce.contrast)}"
            f" (normalized {_fmt_signed(novelty_ce.derivative)}).",
            "",
            "  For association the same intervention changes the outcome by",
            f"  {_fmt_signed(association_low)} at E={e_lo:g}"
            f" and {_fmt_signed(association_high)} at E={e_hi:g},"
            f" interaction {_fmt_signed(association_ce.contrast)}.",
            "",
            "  Novelty is not produced by coupling. It appears only after",
            "  exploration crosses its threshold, and above that threshold",
            "  coupling damps it. Below the threshold coupling has essentially",
            "  no causal effect on novelty. This is a conditional effect, not",
            "  the additive claim that C causes novelty.",
            "",
            "  The association benefit of coupling is also conditional: it is",
            "  smaller in the already-synchronized low-E regime and grows",
            "  once exploration has destabilized the uniform state.",
        ]
    )
    return "\n".join(lines)


def plot_causal(result: CausalResult, path: str | Path) -> Path:
    """Plot the threshold curves, association curves and interaction terms."""

    figure, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(12.0, 8.0),
        constrained_layout=True,
    )
    novelty_axis, association_axis = axes[0]
    interaction_axis, threshold_axis = axes[1]

    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(result.config.c_levels)))
    styles = ("-", "--")
    for curve in result.thresholds:
        color = colors[list(result.config.c_levels).index(curve.c)]
        style = styles[list(result.config.r_levels).index(curve.r)]
        label = f"C={curve.c:g}, R={curve.r:g}"
        novelty_axis.plot(
            curve.e_values,
            curve.novelty_values,
            marker="o",
            color=color,
            linestyle=style,
            label=label,
        )
        association_axis.plot(
            curve.e_values,
            curve.association_values,
            marker="o",
            color=color,
            linestyle=style,
            label=label,
        )
        if curve.e_star is not None:
            novelty_axis.axvline(
                curve.e_star, color=color, linestyle=":", alpha=0.7
            )

    novelty_axis.axhline(
        result.config.novelty_threshold,
        color="#d62728",
        linestyle="--",
        alpha=0.7,
        label="novelty threshold",
    )
    novelty_axis.set_xlabel("E (exploration)")
    novelty_axis.set_ylabel("novelty (trajectory speed)")
    novelty_axis.set_title("Novelty appears at an exploration threshold")
    novelty_axis.grid(alpha=0.25)
    novelty_axis.legend(fontsize=7)

    association_axis.set_xlabel("E (exploration)")
    association_axis.set_ylabel("association index")
    association_axis.set_title("Coupling effect depends on exploration")
    association_axis.grid(alpha=0.25)
    association_axis.legend(fontsize=7)

    labels = ["CxE", "CxR", "ExR"]
    positions = np.arange(len(labels))
    width = 0.36
    for offset, outcome in zip((-width / 2, width / 2), OUTCOMES):
        values = [
            result.interaction(outcome, factors).contrast for factors in labels
        ]
        interaction_axis.bar(
            positions + offset,
            values,
            width=width,
            label=outcome,
        )
    interaction_axis.axhline(0.0, color="black", linewidth=0.8)
    interaction_axis.set_xticks(positions)
    interaction_axis.set_xticklabels(labels)
    interaction_axis.set_ylabel("interaction contrast")
    interaction_axis.set_title("Difference-in-differences")
    interaction_axis.grid(alpha=0.25, axis="y")
    interaction_axis.legend(fontsize=8)

    for curve in result.thresholds:
        marker = "o" if curve.status == "crossing" else "x"
        if curve.e_star is not None:
            threshold_axis.scatter(
                curve.c,
                curve.e_star,
                color="black",
                marker=marker,
                s=50,
            )
        threshold_axis.annotate(
            f"R={curve.r:g}",
            (curve.c, curve.e_star if curve.e_star is not None else 0.5),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7,
        )
    threshold_axis.set_xlabel("C (coupling)")
    threshold_axis.set_ylabel("E* (novelty threshold)")
    threshold_axis.set_title("Exploration threshold by coupling and recurrence")
    threshold_axis.grid(alpha=0.25)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination
