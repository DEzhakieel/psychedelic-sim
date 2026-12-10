"""Slow parameter schedules for the dynamical-systems experiment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import PARAMETER_SIZE, ParameterTarget


@dataclass(frozen=True)
class ThetaSchedule:
    """Piecewise-linear interpolation between parameter keyframes.

    Fractions are normalized to ``[0, 1]`` over the experiment duration.
    """

    fractions: tuple[float, ...]
    thetas: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if len(self.fractions) < 2:
            raise ValueError("a schedule needs at least two keyframes")
        if len(self.fractions) != len(self.thetas):
            raise ValueError("fractions and thetas must have the same length")
        if self.fractions[0] != 0.0 or self.fractions[-1] != 1.0:
            raise ValueError("schedule must start at 0.0 and end at 1.0")
        if any(b <= a for a, b in zip(self.fractions, self.fractions[1:])):
            raise ValueError("fractions must be strictly increasing")
        for theta in self.thetas:
            if len(theta) != PARAMETER_SIZE:
                raise ValueError(f"each theta must contain {PARAMETER_SIZE} values")
            if any(not 0.0 <= value <= 1.0 for value in theta):
                raise ValueError("theta values must be in [0, 1]")

    @property
    def fraction_array(self) -> np.ndarray:
        return np.asarray(self.fractions, dtype=float)

    @property
    def theta_array(self) -> np.ndarray:
        return np.asarray(self.thetas, dtype=float)

    def at(self, fraction: float) -> np.ndarray:
        f = float(np.clip(fraction, 0.0, 1.0))
        values = [
            np.interp(f, self.fraction_array, self.theta_array[:, i])
            for i in range(PARAMETER_SIZE)
        ]
        return np.asarray(values, dtype=float)

    def at_time(self, t: float, duration: float) -> np.ndarray:
        if duration <= 0.0:
            raise ValueError("duration must be positive")
        return self.at(float(t) / duration)


def build_roundtrip_schedule(
    baseline: ParameterTarget,
    target: ParameterTarget,
    *,
    settle_alpha: float = 0.45,
) -> ThetaSchedule:
    """Ramp from baseline to target, then settle into a multistable region.

    The default schedule is:

    * 0-10%: hold baseline
    * 10-50%: ramp baseline -> target
    * 50-65%: hold target (chaotic exploration)
    * 65-85%: ramp target -> settle
    * 85-100%: hold settle
    """

    if not 0.0 <= settle_alpha <= 1.0:
        raise ValueError("settle_alpha must be in [0, 1]")

    start = baseline.as_array()
    peak = target.as_array()
    settle = start + settle_alpha * (peak - start)

    keyframes = (
        (0.0, tuple(start)),
        (0.10, tuple(start)),
        (0.50, tuple(peak)),
        (0.65, tuple(peak)),
        (0.85, tuple(settle)),
        (1.0, tuple(settle)),
    )
    return ThetaSchedule(
        fractions=tuple(fraction for fraction, _ in keyframes),
        thetas=tuple(theta for _, theta in keyframes),
    )
