"""Parameter and process definitions for the cognitive dynamical system."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

PARAMETER_NAMES: tuple[str, ...] = (
    "P",
    "E",
    "R",
    "C",
    "A",
    "S",
    "G",
    "M",
    "T",
    "N",
)
PROCESS_NAMES: tuple[str, ...] = ("S", "PE", "SM", "AT", "AF", "RF", "EN", "GI")

PARAMETER_SIZE = len(PARAMETER_NAMES)
PROCESS_SIZE = len(PROCESS_NAMES)

#: Column names for exported trajectories. Prefixing avoids collisions such as
#: the control axis ``S`` and the process ``S``.
THETA_COLUMNS: tuple[str, ...] = tuple(f"theta_{name}" for name in PARAMETER_NAMES)
PROCESS_COLUMNS: tuple[str, ...] = tuple(f"x_{name}" for name in PROCESS_NAMES)

#: Neutral baseline: every control at its midpoint, except noise, which is off.
BASELINE_PARAMETERS = np.array([0.5] * (PARAMETER_SIZE - 1) + [0.0], dtype=float)


@dataclass(frozen=True)
class ParameterTarget:
    """A normalized target parameter vector in ``[0, 1]``.

    Axes: predictive precision (P), exploration (E), recurrence (R),
    cross-module coupling (C), attention selectivity (A), self-model
    stability (S), grounding (G), memory persistence (M), temporal
    integration (T) and noise/perturbation (N).
    """

    P: float = 0.5
    E: float = 0.5
    R: float = 0.5
    C: float = 0.5
    A: float = 0.5
    S: float = 0.5
    G: float = 0.5
    M: float = 0.5
    T: float = 0.5
    N: float = 0.0

    def __post_init__(self) -> None:
        for name in PARAMETER_NAMES:
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")

    def as_array(self) -> np.ndarray:
        return np.array([getattr(self, name) for name in PARAMETER_NAMES], dtype=float)

    def as_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in PARAMETER_NAMES}

    def with_overrides(self, overrides: Mapping[str, float | None]) -> ParameterTarget:
        values = self.as_dict()
        for name, value in overrides.items():
            if name not in values:
                raise KeyError(f"unknown parameter {name!r}")
            if value is not None:
                values[name] = float(value)
        return ParameterTarget(**values)
