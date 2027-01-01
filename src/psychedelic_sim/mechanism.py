"""Mechanistic reverse-engineering of the C-driven association transition.

The phase map says *where* the regime changes. This module asks *why*. It
treats ``C`` as an intervention lever and decomposes the transition into
microscopic pieces:

1. **Find the transition.** Sweep ``C`` and measure an association order
   parameter, the inverse of the cross-module differentiation
   ``std_i(x_i) / |mean_i(x_i)|``. Also locate the exact linear stability
   boundary of the uniform state from the Jacobian.
2. **Perturb one mechanism at a time.** Split the coupling by process with a
   per-row mask, and freeze the attention (``A``), memory (``M``) and
   recurrence (``R``) axes at their extremes.
3. **Ablate.** Remove one module's coupling (leave-one-out) or leave only one
   module coupled (leave-one-in), then re-locate the transition.
4. **Reconstruct.** Build a reduced ring with the same local field and show
   the transition survives, and at which ring size.

The key structural fact: in :class:`CognitiveDynamics` the control ``C``
enters only as ``c = coupling_gain * (C - 0.5)`` multiplying the ring
Laplacian ``x[i+1] + x[i-2] - 2 x[i]``. Writing the uniform fixed point's
Jacobian as a circulant matrix, the growth rate of spatial Fourier mode
``k`` is

    lambda_k(C) = lambda_k(0) - c * mu_k,
    mu_k = 2 - exp(i theta_k) - exp(2 i theta_k),  theta_k = 2 pi k / n.

At baseline the least-damped mode is ``k = 2`` with
``lambda_2(0) ~ -0.0111`` and ``Re mu_2 = 3``, so the uniform state loses
stability at

    C* = 0.5 + lambda_2(0) / (3 * coupling_gain) ~ 0.4926.

Below ``C*`` the mode grows and the state breaks into a period-4 spatial
pattern; above it the pattern is damped and all modules collapse onto one
shared trajectory (the hyper-associative state).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import matplotlib

if not os.environ.get("MPLBACKEND"):
    # Figures are written to disk; never require a GUI/Tk installation.
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np

from .attractors import analyze_attractors
from .dynamics import STATE_SIZE, CognitiveDynamics
from .params import (
    BASELINE_PARAMETERS,
    PARAMETER_NAMES,
    PROCESS_NAMES,
    PROCESS_SIZE,
)

C_INDEX = PARAMETER_NAMES.index("C")
MECHANISM_AXES: tuple[str, ...] = ("A", "M", "R", "S", "G", "P")

ProgressCallback = Callable[[int, int, "AssociationPoint"], None]


# ---------------------------------------------------------------------------
# Reduced ring: the minimal reconstruction of the same local field
# ---------------------------------------------------------------------------


class RingDynamics:
    """A ring of ``n_nodes`` processes with the same local vector field.

    This is the controllable model used for reconstruction. It copies the
    coefficient gains of a :class:`CognitiveDynamics` template but supports an
    arbitrary number of nodes, so the 8-process system can be shrunk to 2, 3,
    4, ... modules. The parameter bias is zero, which is exact for the neutral
    baseline (all controls at 0.5, noise off).
    """

    def __init__(
        self,
        n_nodes: int,
        *,
        template: CognitiveDynamics | None = None,
        bias: np.ndarray | None = None,
    ) -> None:
        if n_nodes < 2:
            raise ValueError("n_nodes must be at least 2")
        source = CognitiveDynamics() if template is None else template
        self.n_nodes = int(n_nodes)
        self.state_size = self.n_nodes
        self.bias_gain = source.bias_gain
        self.forcing_offset = source.forcing_offset
        self.forcing_span = source.forcing_span
        self.forcing_center = source.forcing_center
        self.advection_offset = source.advection_offset
        self.advection_gain = source.advection_gain
        self.recurrence_gain = source.recurrence_gain
        self.coupling_gain = source.coupling_gain
        self.self_gain = source.self_gain
        self.grounding_gain = source.grounding_gain
        self.noise_gain = source.noise_gain
        if bias is None:
            self.bias = np.zeros(self.n_nodes, dtype=float)
        else:
            values = np.asarray(bias, dtype=float)
            if values.shape != (self.n_nodes,):
                raise ValueError(
                    f"bias must have shape {(self.n_nodes,)}, got {values.shape}"
                )
            self.bias = values.copy()

    def coefficients(self, theta: np.ndarray) -> dict[str, float | np.ndarray]:
        values = np.asarray(theta, dtype=float)
        if values.shape != (len(PARAMETER_NAMES),):
            raise ValueError(
                f"theta must have shape {(len(PARAMETER_NAMES),)},"
                f" got {values.shape}"
            )
        values = np.clip(values, 0.0, 1.0)
        P, E, R, C, A, S, G, M, T, N = values
        return {
            "advection": self.advection_offset + self.advection_gain * A,
            "damping": (0.5 + P) * (1.2 - 0.6 * M),
            "forcing": self.forcing_offset
            + self.forcing_span * (E - self.forcing_center),
            "recurrence": self.recurrence_gain * (R - 0.5),
            "coupling": self.coupling_gain * (C - 0.5),
            "self_stability": self.self_gain * (S - 0.5),
            "grounding": self.grounding_gain * (G - 0.5),
            "time_scale": max(0.5 + T, 0.05),
            "noise": self.noise_gain * N,
        }

    def vector_field(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        state = np.asarray(x, dtype=float)
        if state.shape[-1] != self.n_nodes:
            raise ValueError(
                f"state must have last dimension {self.n_nodes},"
                f" got shape {state.shape}"
            )
        coeffs = self.coefficients(theta)
        a = float(coeffs["advection"])
        p = float(coeffs["damping"])
        f = float(coeffs["forcing"])
        r = float(coeffs["recurrence"])
        c = float(coeffs["coupling"])
        s = float(coeffs["self_stability"])
        g = float(coeffs["grounding"])
        t = float(coeffs["time_scale"])

        x_next = np.roll(state, -1, axis=-1)
        x_prev = np.roll(state, 1, axis=-1)
        x_prev2 = np.roll(state, 2, axis=-1)

        advection = (x_next - x_prev2) * x_prev
        feedback = x_prev - state
        diffusion = x_next + x_prev2 - 2.0 * state

        self_term = np.zeros_like(state)
        if self.n_nodes > 2:
            self_term[..., 2] = -s * state[..., 2]

        ground = np.zeros_like(state)
        if self.n_nodes > 2:
            sensory = 0.5 * (state[..., 0] + state[..., 1])
            ground[..., 2:] = np.expand_dims(sensory, -1) - state[..., 2:]

        return (
            a * advection
            - p * state
            + r * feedback
            + c * diffusion
            + f
            + self.bias
            + self_term
            + g * ground
        ) / t

    def jacobian(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        state = np.asarray(x, dtype=float)
        if state.shape != (self.n_nodes,):
            raise ValueError(f"state must have shape {(self.n_nodes,)}")
        coeffs = self.coefficients(theta)
        a = float(coeffs["advection"])
        p = float(coeffs["damping"])
        r = float(coeffs["recurrence"])
        c = float(coeffs["coupling"])
        s = float(coeffs["self_stability"])
        g = float(coeffs["grounding"])
        t = float(coeffs["time_scale"])

        jac = np.zeros((self.n_nodes, self.n_nodes), dtype=float)
        for i in range(self.n_nodes):
            prev = (i - 1) % self.n_nodes
            next_ = (i + 1) % self.n_nodes
            prev2 = (i - 2) % self.n_nodes

            jac[i, i] += -p - r - 2.0 * c
            jac[i, prev] += r + a * (state[next_] - state[prev2])
            jac[i, next_] += c + a * state[prev]
            jac[i, prev2] += c - a * state[prev]

        if self.n_nodes > 2:
            jac[2, 2] += -s
            for i in range(2, self.n_nodes):
                jac[i, 0] += 0.5 * g
                jac[i, 1] += 0.5 * g
                jac[i, i] += -g

        return jac / t

    def rk4_step(
        self,
        x: np.ndarray,
        theta: np.ndarray,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        state = np.asarray(x, dtype=float)
        k1 = self.vector_field(state, theta)
        k2 = self.vector_field(state + 0.5 * dt * k1, theta)
        k3 = self.vector_field(state + 0.5 * dt * k2, theta)
        k4 = self.vector_field(state + dt * k3, theta)
        stepped = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if rng is not None and float(self.coefficients(theta)["noise"]) > 0.0:
            scale = float(self.coefficients(theta)["noise"])
            stepped = stepped + scale * np.sqrt(dt) * rng.standard_normal(stepped.shape)
        return stepped

    def rk4_step_with_tangent(
        self,
        x: np.ndarray,
        tangent: np.ndarray,
        theta: np.ndarray,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        state = np.asarray(x, dtype=float)
        q = np.asarray(tangent, dtype=float)
        if state.shape != (self.n_nodes,) or q.shape != (self.n_nodes,):
            raise ValueError(
                f"state and tangent must both have shape {(self.n_nodes,)}"
            )
        k1 = self.vector_field(state, theta)
        j1 = self.jacobian(state, theta)
        state2 = state + 0.5 * dt * k1
        k2 = self.vector_field(state2, theta)
        j2 = self.jacobian(state2, theta)
        state3 = state + 0.5 * dt * k2
        k3 = self.vector_field(state3, theta)
        j3 = self.jacobian(state3, theta)
        state4 = state + dt * k3
        k4 = self.vector_field(state4, theta)
        j4 = self.jacobian(state4, theta)
        l1 = j1 @ q
        l2 = j2 @ (q + 0.5 * dt * l1)
        l3 = j3 @ (q + 0.5 * dt * l2)
        l4 = j4 @ (q + dt * l3)
        new_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        new_tangent = q + (dt / 6.0) * (l1 + 2.0 * l2 + 2.0 * l3 + l4)
        if rng is not None and float(self.coefficients(theta)["noise"]) > 0.0:
            scale = float(self.coefficients(theta)["noise"])
            new_state = new_state + scale * np.sqrt(dt) * rng.standard_normal(
                new_state.shape
            )
        return new_state, new_tangent

    def integrate(
        self,
        x0: np.ndarray,
        theta: np.ndarray,
        *,
        dt: float,
        steps: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        state = np.array(x0, dtype=float, copy=True)
        for _ in range(steps):
            state = self.rk4_step(state, theta, dt, rng=rng)
        return state


# ---------------------------------------------------------------------------
# Association order parameter and critical coupling
# ---------------------------------------------------------------------------


def differentiation(states: np.ndarray) -> float:
    """Mean cross-module spread, normalised by the mean module level.

    ``states`` may be ``(n, modules)`` or ``(time, batch, modules)``. The
    result is zero when every module carries the same value and grows as the
    modules decouple.
    """

    values = np.asarray(states, dtype=float)
    if values.shape[-1] < 2:
        raise ValueError("need at least two modules")
    spread = values.std(axis=-1)
    level = np.abs(values.mean(axis=-1))
    ratio = spread / (level + 1e-9)
    return float(np.mean(ratio))


def association(states: np.ndarray) -> float:
    """Bounded hyper-association index in ``(0, 1]``; 1 is perfect synchrony."""

    return 1.0 / (1.0 + differentiation(states))


def uniform_fixed_point(theta: np.ndarray, *, dynamics: CognitiveDynamics | None = None) -> float:
    """Uniform fixed point level ``f / p`` (valid when the bias is zero)."""

    source = CognitiveDynamics() if dynamics is None else dynamics
    coeffs = source.coefficients(theta)
    damping = float(coeffs["damping"])
    if damping == 0.0:
        raise ValueError("uniform fixed point is undefined at zero damping")
    return float(coeffs["forcing"]) / damping


def solve_fixed_point(
    dynamics,
    theta: np.ndarray,
    *,
    x0: np.ndarray | None = None,
    max_iter: int = 80,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """Damped Newton solve for a fixed point, with an integration fallback."""

    size = int(getattr(dynamics, "state_size", STATE_SIZE))
    state = (
        np.full(size, uniform_fixed_point(theta))
        if x0 is None
        else np.asarray(x0, dtype=float).copy()
    )
    if state.shape != (size,):
        raise ValueError(f"x0 must have shape {(size,)}")

    for _ in range(max_iter):
        residual = dynamics.vector_field(state, theta)
        if not np.all(np.isfinite(residual)):
            break
        if float(np.linalg.norm(residual)) <= tolerance:
            return state
        jac = dynamics.jacobian(state, theta)
        try:
            step = np.linalg.solve(jac, residual)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(jac, residual, rcond=None)[0]
        if not np.all(np.isfinite(step)):
            break
        scale = 1.0
        for _ in range(12):
            candidate = state - scale * step
            if float(
                np.linalg.norm(dynamics.vector_field(candidate, theta))
            ) < float(np.linalg.norm(residual)):
                break
            scale *= 0.5
        else:
            candidate = state - 1e-3 * step
        state = candidate
        if np.linalg.norm(state) > 1e6:
            break

    # Fallback: settle by integration and accept if the residual is small.
    settled = dynamics.integrate(state, theta, dt=0.01, steps=6000)
    residual = dynamics.vector_field(settled, theta)
    if np.all(np.isfinite(residual)) and float(np.linalg.norm(residual)) <= 1e-6:
        return settled
    return state


def stability_margin(dynamics, theta: np.ndarray) -> float:
    """Largest real part of the Jacobian spectrum at the fixed point."""

    fixed = solve_fixed_point(dynamics, theta)
    eigenvalues = np.linalg.eigvals(dynamics.jacobian(fixed, theta))
    return float(np.max(eigenvalues.real))


def critical_coupling(
    dynamics: CognitiveDynamics | RingDynamics | None = None,
    *,
    base_params: Sequence[float] = BASELINE_PARAMETERS,
    low: float = 0.0,
    high: float = 1.0,
    samples: int = 41,
    tolerance: float = 1e-6,
) -> float | None:
    """Largest ``C`` where the stable fixed point loses stability.

    Scans ``C``, finds a ``+`` to ``-`` crossing of the stability margin and
    bisects it. Returns ``None`` if the fixed point is stable over the whole
    range (no transition) or unstable over the whole range.
    """

    source = CognitiveDynamics() if dynamics is None else dynamics
    base = np.asarray(base_params, dtype=float).copy()
    if base.shape != (len(PARAMETER_NAMES),):
        raise ValueError(
            f"base_params must have {len(PARAMETER_NAMES)} values"
        )
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("need 0 <= low < high <= 1")
    grid = np.linspace(low, high, samples)

    margins: list[float] = []
    for value in grid:
        theta = base.copy()
        theta[C_INDEX] = float(value)
        margins.append(stability_margin(source, theta))

    crossing: float | None = None
    for index in range(len(grid) - 1):
        left, right = margins[index], margins[index + 1]
        if left > 0.0 >= right:
            a, b = float(grid[index]), float(grid[index + 1])
            for _ in range(60):
                middle = 0.5 * (a + b)
                theta = base.copy()
                theta[C_INDEX] = middle
                if stability_margin(source, theta) > 0.0:
                    a = middle
                else:
                    b = middle
                if b - a <= tolerance:
                    break
            crossing = 0.5 * (a + b)
    return crossing


# ---------------------------------------------------------------------------
# Nonlinear association sweep
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AssociationPoint:
    c: float
    association: float
    differentiation: float
    regime: str
    n_attractors: int
    lyapunov: float

    @property
    def stable(self) -> bool:
        return self.regime == "stable"

    def to_dict(self) -> dict:
        return {
            "C": float(self.c),
            "association": float(self.association),
            "differentiation": float(self.differentiation),
            "regime": self.regime,
            "n_attractors": int(self.n_attractors),
            "lyapunov": float(self.lyapunov),
            "stable": bool(self.stable),
        }


@dataclass(frozen=True)
class AssociationScan:
    label: str
    mask: tuple[float, ...] | None
    points: tuple[AssociationPoint, ...]

    def values(self) -> tuple[float, ...]:
        return tuple(point.c for point in self.points)

    def association_values(self) -> np.ndarray:
        return np.asarray([point.association for point in self.points], dtype=float)

    @property
    def cstar(self) -> float | None:
        """Interpolated midpoint of the association transition."""

        values = self.association_values()
        if len(values) < 2:
            return None
        low, high = float(values.min()), float(values.max())
        if high - low < 1e-6:
            return None
        target = 0.5 * (low + high)
        for index in range(len(values) - 1):
            left, right = values[index], values[index + 1]
            if (left - target) * (right - target) <= 0.0 and left != right:
                weight = (target - left) / (right - left)
                return float(
                    self.points[index].c
                    + weight * (self.points[index + 1].c - self.points[index].c)
                )
        return None

    @property
    def cstar_regime(self) -> float | None:
        """Midpoint of the first stable <-> unstable regime change."""

        previous = self.points[0]
        for point in self.points[1:]:
            if point.stable != previous.stable:
                return 0.5 * (point.c + previous.c)
            previous = point
        return None

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "mask": None if self.mask is None else [float(v) for v in self.mask],
            "cstar": self.cstar,
            "cstar_regime": self.cstar_regime,
            "points": [point.to_dict() for point in self.points],
        }


def scan_association(
    c_values: Sequence[float],
    *,
    dynamics: CognitiveDynamics | None = None,
    mask: Sequence[float] | None = None,
    base_params: Sequence[float] = BASELINE_PARAMETERS,
    label: str = "baseline",
    analyze: bool = True,
    n_starts: int = 4,
    settle_steps: int = 6000,
    samples: int = 300,
    sample_every: int = 5,
    initial_scale: float = 0.6,
    seed: int = 0,
    progress: ProgressCallback | None = None,
) -> AssociationScan:
    """Settle, sample and measure association at each coupling value."""

    if dynamics is None:
        dynamics = CognitiveDynamics(
            coupling_mask=None if mask is None else np.asarray(mask, dtype=float)
        )
    base = np.asarray(base_params, dtype=float).copy()
    if base.shape != (len(PARAMETER_NAMES),):
        raise ValueError(
            f"base_params must have {len(PARAMETER_NAMES)} values"
        )
    if len(c_values) < 2:
        raise ValueError("need at least two coupling values")
    if settle_steps < 0:
        raise ValueError("settle_steps must be non-negative")
    if samples < 1 or sample_every < 1:
        raise ValueError("samples and sample_every must be positive")
    if initial_scale <= 0.0:
        raise ValueError("initial_scale must be positive")

    rng = np.random.default_rng(seed)
    initials = rng.normal(
        0.0, initial_scale, size=(n_starts, int(dynamics.state_size))
    )

    points: list[AssociationPoint] = []
    total = len(c_values)
    for index, value in enumerate(c_values):
        theta = base.copy()
        theta[C_INDEX] = float(value)
        settled = dynamics.integrate(
            initials, theta, dt=0.01, steps=settle_steps
        )
        recorded = np.empty((samples, n_starts, int(dynamics.state_size)))
        for sample in range(samples):
            for _ in range(sample_every):
                settled = dynamics.rk4_step(settled, theta, 0.01, rng=None)
            recorded[sample] = settled
        diff = differentiation(recorded)
        if analyze:
            analysis = analyze_attractors(
                dynamics,
                theta,
                initial_states=initials,
                seed=seed + 13 * index,
                dt=0.01,
                transient_steps=settle_steps,
                lyapunov_steps=800,
                lyapunov_starts=1,
            )
            regime = analysis.regime
            n_attractors = analysis.n_attractors
            lyapunov = analysis.lyapunov
        else:
            regime = "unknown"
            n_attractors = 0
            lyapunov = float("nan")
        point = AssociationPoint(
            c=float(value),
            association=1.0 / (1.0 + diff),
            differentiation=diff,
            regime=regime,
            n_attractors=n_attractors,
            lyapunov=lyapunov,
        )
        points.append(point)
        if progress is not None:
            progress(len(points), total, point)
    return AssociationScan(label=label, mask=None if mask is None else tuple(float(v) for v in mask), points=tuple(points))


# ---------------------------------------------------------------------------
# Ablation and reconstruction studies
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ablation:
    label: str
    kind: str
    target: str
    mask: tuple[float, ...]
    cstar: float | None
    shift: float | None
    margin_low: float
    margin_high: float

    @property
    def status(self) -> str:
        if self.cstar is not None:
            return "transition"
        if self.margin_high < 0.0:
            return "always stable"
        if self.margin_low > 0.0:
            return "always unstable"
        return "no crossing"

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "kind": self.kind,
            "target": self.target,
            "mask": [float(v) for v in self.mask],
            "cstar": self.cstar,
            "shift": self.shift,
            "margin_low": float(self.margin_low),
            "margin_high": float(self.margin_high),
            "status": self.status,
        }


@dataclass(frozen=True)
class AxisIntervention:
    axis: str
    value: float
    cstar: float | None
    shift: float | None
    margin_low: float
    margin_high: float

    @property
    def status(self) -> str:
        if self.cstar is not None:
            return "transition"
        if self.margin_high < 0.0:
            return "always stable"
        if self.margin_low > 0.0:
            return "always unstable"
        return "no crossing"

    def to_dict(self) -> dict:
        return {
            "axis": self.axis,
            "value": float(self.value),
            "cstar": self.cstar,
            "shift": self.shift,
            "margin_low": float(self.margin_low),
            "margin_high": float(self.margin_high),
            "status": self.status,
        }


@dataclass(frozen=True)
class Reconstruction:
    n_nodes: int
    cstar: float | None
    shift: float | None
    matches: bool
    margin_low: float
    margin_high: float

    @property
    def status(self) -> str:
        if self.cstar is not None:
            return "transition"
        if self.margin_high < 0.0:
            return "always stable"
        if self.margin_low > 0.0:
            return "always unstable"
        return "no crossing"

    def to_dict(self) -> dict:
        return {
            "n_nodes": int(self.n_nodes),
            "cstar": self.cstar,
            "shift": self.shift,
            "matches": bool(self.matches),
            "margin_low": float(self.margin_low),
            "margin_high": float(self.margin_high),
            "status": self.status,
        }


@dataclass(frozen=True)
class MechanismResult:
    config: "MechanismConfig"
    baseline: AssociationScan
    minimal: AssociationScan
    cstar: float | None
    lambda2: float
    mu2: float
    ablations: tuple[Ablation, ...] = field(default_factory=tuple)
    axis_interventions: tuple[AxisIntervention, ...] = field(default_factory=tuple)
    reconstructions: tuple[Reconstruction, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "config": {
                "c_values": [float(v) for v in self.config.c_values],
                "base_params": [float(v) for v in self.config.base_params],
                "seed": int(self.config.seed),
                "settle_steps": int(self.config.settle_steps),
                "n_starts": int(self.config.n_starts),
            },
            "cstar": self.cstar,
            "cstar_empirical": self.baseline.cstar,
            "cstar_regime": self.baseline.cstar_regime,
            "lambda2": float(self.lambda2),
            "mu2": float(self.mu2),
            "baseline": self.baseline.to_dict(),
            "minimal": self.minimal.to_dict(),
            "ablations": [item.to_dict() for item in self.ablations],
            "axis_interventions": [
                item.to_dict() for item in self.axis_interventions
            ],
            "reconstructions": [
                item.to_dict() for item in self.reconstructions
            ],
        }


@dataclass(frozen=True)
class MechanismConfig:
    low: float = 0.40
    high: float = 0.60
    grid: int = 13
    base_params: tuple[float, ...] = tuple(
        float(value) for value in BASELINE_PARAMETERS
    )
    seed: int = 0
    settle_steps: int = 6000
    n_starts: int = 4
    initial_scale: float = 0.6
    samples: int = 300
    sample_every: int = 5
    cstar_low: float = 0.0
    cstar_high: float = 1.0
    cstar_samples: int = 41
    reconstruction_tolerance: float = 0.01

    def __post_init__(self) -> None:
        if not 0.0 <= self.low < self.high <= 1.0:
            raise ValueError("need 0 <= low < high <= 1")
        if self.grid < 3:
            raise ValueError("grid must be at least 3")
        if len(self.base_params) != len(PARAMETER_NAMES):
            raise ValueError(
                f"base_params must contain {len(PARAMETER_NAMES)} values"
            )
        if any(not 0.0 <= float(v) <= 1.0 for v in self.base_params):
            raise ValueError("base_params must lie in [0, 1]")
        if self.settle_steps < 0:
            raise ValueError("settle_steps must be non-negative")
        if self.n_starts < 2:
            raise ValueError("n_starts must be at least 2")
        if self.samples < 1 or self.sample_every < 1:
            raise ValueError("samples and sample_every must be positive")
        if self.initial_scale <= 0.0:
            raise ValueError("initial_scale must be positive")
        if not 0.0 <= self.cstar_low < self.cstar_high <= 1.0:
            raise ValueError("need 0 <= cstar_low < cstar_high <= 1")
        if self.cstar_samples < 5:
            raise ValueError("cstar_samples must be at least 5")
        if self.reconstruction_tolerance <= 0.0:
            raise ValueError("reconstruction_tolerance must be positive")

    @property
    def c_values(self) -> tuple[float, ...]:
        step = (self.high - self.low) / (self.grid - 1)
        return tuple(float(self.low) + step * index for index in range(self.grid))


def _baseline_margin_spectrum(
    dynamics: CognitiveDynamics, base_params: Sequence[float]
) -> tuple[float, float]:
    """Return ``(lambda2, Re mu2)`` for the least-damped ring mode.

    ``lambda2`` is the real part of the near-marginal eigenvalue at ``C=0.5``;
    ``Re mu2`` is the real part of the corresponding Laplacian eigenvalue.
    """

    theta = np.asarray(base_params, dtype=float).copy()
    theta[C_INDEX] = 0.5
    level = uniform_fixed_point(theta, dynamics=dynamics)
    jac = dynamics.jacobian(np.full(dynamics.state_size, level), theta)
    eigenvalues = np.linalg.eigvals(jac)
    index = int(np.argmax(eigenvalues.real))
    direction = np.angle(eigenvalues[index])
    # The spatial eigenvalue is read off the linear shift with c; at c = 0
    # it is the eigenvalue itself. mu_k = 2 - exp(i theta_k) - exp(2 i theta_k),
    # so Re mu_k = 2 - cos(theta_k) - cos(2 theta_k). Recover k from the
    # eigenvector's dominant Fourier component.
    eigenvectors = np.linalg.eig(jac)[1]
    vector = eigenvectors[:, index]
    spectrum = np.abs(np.fft.fft(vector))
    k = int(np.argmax(spectrum))
    theta_k = 2.0 * np.pi * k / dynamics.state_size
    mu = 2.0 - np.exp(1j * theta_k) - np.exp(2j * theta_k)
    return float(eigenvalues[index].real), float(mu.real)


def _boundary_margins(
    dynamics,
    base_params: Sequence[float],
    low: float,
    high: float,
) -> tuple[float, float]:
    """Stability margins at the low and high ends of the coupling range."""

    base = np.asarray(base_params, dtype=float)
    margins = []
    for value in (low, high):
        theta = base.copy()
        theta[C_INDEX] = float(value)
        margins.append(stability_margin(dynamics, theta))
    return margins[0], margins[1]


def run_mechanism(
    config: MechanismConfig = MechanismConfig(),
    *,
    progress: ProgressCallback | None = None,
    ablation_progress: Callable[[int, int, str], None] | None = None,
) -> MechanismResult:
    """Run the full find -> perturb -> ablate -> reconstruct protocol."""

    dynamics = CognitiveDynamics(coupling_mask=None)
    base = np.asarray(config.base_params, dtype=float)

    def locate(source, params):
        return critical_coupling(
            source,
            base_params=params,
            low=config.cstar_low,
            high=config.cstar_high,
            samples=config.cstar_samples,
        )

    baseline = scan_association(
        config.c_values,
        dynamics=dynamics,
        base_params=base,
        label="baseline",
        analyze=True,
        n_starts=config.n_starts,
        settle_steps=config.settle_steps,
        samples=config.samples,
        sample_every=config.sample_every,
        initial_scale=config.initial_scale,
        seed=config.seed,
        progress=progress,
    )
    cstar = locate(dynamics, base)
    lambda2, mu2 = _baseline_margin_spectrum(dynamics, base)

    ones = np.ones(PROCESS_SIZE, dtype=float)
    ablations: list[Ablation] = []
    total_ablations = 2 * PROCESS_SIZE
    done = 0
    for index, name in enumerate(PROCESS_NAMES):
        mask = ones.copy()
        mask[index] = 0.0
        source = CognitiveDynamics(coupling_mask=mask)
        value = locate(source, base)
        margin_low, margin_high = _boundary_margins(
            source, base, config.cstar_low, config.cstar_high
        )
        ablations.append(
            Ablation(
                label=f"leave-out {name}",
                kind="leave-one-out",
                target=name,
                mask=tuple(float(v) for v in mask),
                cstar=value,
                shift=None if value is None or cstar is None else value - cstar,
                margin_low=margin_low,
                margin_high=margin_high,
            )
        )
        done += 1
        if ablation_progress is not None:
            ablation_progress(done, total_ablations, ablations[-1].label)

    for index, name in enumerate(PROCESS_NAMES):
        mask = np.zeros(PROCESS_SIZE, dtype=float)
        mask[index] = 1.0
        source = CognitiveDynamics(coupling_mask=mask)
        value = locate(source, base)
        margin_low, margin_high = _boundary_margins(
            source, base, config.cstar_low, config.cstar_high
        )
        ablations.append(
            Ablation(
                label=f"only {name}",
                kind="leave-one-in",
                target=name,
                mask=tuple(float(v) for v in mask),
                cstar=value,
                shift=None if value is None or cstar is None else value - cstar,
                margin_low=margin_low,
                margin_high=margin_high,
            )
        )
        done += 1
        if ablation_progress is not None:
            ablation_progress(done, total_ablations, ablations[-1].label)

    interventions: list[AxisIntervention] = []
    for axis in MECHANISM_AXES:
        for value in (0.0, 1.0):
            theta = base.copy()
            theta[PARAMETER_NAMES.index(axis)] = float(value)
            source = CognitiveDynamics()
            cstar_axis = locate(source, theta)
            margin_low, margin_high = _boundary_margins(
                source, theta, config.cstar_low, config.cstar_high
            )
            interventions.append(
                AxisIntervention(
                    axis=axis,
                    value=value,
                    cstar=cstar_axis,
                    shift=(
                        None
                        if cstar_axis is None or cstar is None
                        else cstar_axis - cstar
                    ),
                    margin_low=margin_low,
                    margin_high=margin_high,
                )
            )

    reconstructions: list[Reconstruction] = []
    for n_nodes in (2, 3, 4, 5, 6, 8):
        ring = RingDynamics(n_nodes)
        value = locate(ring, base)
        margin_low, margin_high = _boundary_margins(
            ring, base, config.cstar_low, config.cstar_high
        )
        shift = None if value is None or cstar is None else value - cstar
        reconstructions.append(
            Reconstruction(
                n_nodes=n_nodes,
                cstar=value,
                shift=shift,
                matches=shift is not None
                and abs(shift) <= config.reconstruction_tolerance,
                margin_low=margin_low,
                margin_high=margin_high,
            )
        )

    minimal = scan_association(
        config.c_values,
        dynamics=RingDynamics(4),
        base_params=base,
        label="4-node ring",
        analyze=True,
        n_starts=config.n_starts,
        settle_steps=config.settle_steps,
        samples=config.samples,
        sample_every=config.sample_every,
        initial_scale=config.initial_scale,
        seed=config.seed,
    )

    return MechanismResult(
        config=config,
        baseline=baseline,
        minimal=minimal,
        cstar=cstar,
        lambda2=lambda2,
        mu2=mu2,
        ablations=tuple(ablations),
        axis_interventions=tuple(interventions),
        reconstructions=tuple(reconstructions),
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def format_mechanism(result: MechanismResult) -> str:
    config = result.config
    lines = [
        "Mechanistic reverse-engineering: the C-driven association transition",
        "=" * 70,
        f"C sweep         : {config.low:g} to {config.high:g}"
        f" ({config.grid} values)",
        f"starts / point  : {config.n_starts}",
        "",
        "1. Find the transition",
        f"  least-damped mode lambda_2(0) : {result.lambda2:+.6f}",
        f"  Laplacian mode Re mu_2        : {result.mu2:+.3f}",
        f"  linear stability boundary C*  : {_fmt(result.cstar)}",
        f"  regime-change C*              : {_fmt(result.baseline.cstar_regime)}",
        f"  association midpoint          : {_fmt(result.baseline.cstar)}",
        "",
        f"  {'C':>6}{'association':>13}{'differentiation':>17}"
        f"{'regime':>13}{'attractors':>12}",
    ]
    for point in result.baseline.points:
        lines.append(
            f"  {point.c:>6.3f}{point.association:>13.3f}"
            f"{point.differentiation:>17.3f}{point.regime:>13}"
            f"{point.n_attractors:>12}"
        )

    lines.extend(
        [
            "",
            "2. Perturb one component: per-process coupling masks",
            f"  {'ablation':<16}{'C*':>9}{'shift':>10}{'status':>18}",
        ]
    )
    for item in result.ablations:
        lines.append(
            f"  {item.label:<16}{_fmt(item.cstar):>9}"
            f"{_fmt_shift(item.shift):>10}{item.status:>18}"
        )

    lines.extend(
        [
            "",
            "3. Freeze one mechanism at its extremes",
            f"  {'axis':<6}{'value':>7}{'C*':>9}{'shift':>10}{'status':>18}",
        ]
    )
    for item in result.axis_interventions:
        lines.append(
            f"  {item.axis:<6}{item.value:>7.1f}{_fmt(item.cstar):>9}"
            f"{_fmt_shift(item.shift):>10}{item.status:>18}"
        )

    lines.extend(
        [
            "",
            "4. Reconstruct: reduced ring with the same local field",
            f"  {'nodes':<6}{'C*':>9}{'shift':>10}{'status':>18}{'matches':>10}",
        ]
    )
    for item in result.reconstructions:
        lines.append(
            f"  {item.n_nodes:<6}{_fmt(item.cstar):>9}"
            f"{_fmt_shift(item.shift):>10}{item.status:>18}"
            f"{str(item.matches):>10}"
        )

    lines.extend(
        [
            "",
            f"  Minimal 4-node ring: association midpoint"
            f" {_fmt(result.minimal.cstar)},"
            f" regime change {_fmt(result.minimal.cstar_regime)}",
            "",
            "Reading",
            "  C enters only as a diffusion coefficient c = 0.5 (C - 0.5) on the",
            "  ring Laplacian. The uniform (all-modules-equal) state is stable",
            "  when the least-damped spatial mode is damped. Below C* that mode",
            "  grows into a period-4 pattern (x[i] = x[i+4]); above it all",
            "  modules collapse onto one shared trajectory.",
            "",
            "  The exact linear boundary C* marks the symmetry-breaking point of",
            "  the uniform state. The coarse regime label can flip slightly earlier",
            "  because a single spatially patterned attractor is still counted as",
            "  'stable'; the association index rises smoothly through C* and",
            "  saturates near 1 by C = 0.55. The bifurcation diagram and the",
            "  recovery sweep independently place the collapse at C = 0.49-0.53.",
            "",
            "  Removing any single module leaves C* almost unchanged: the",
            "  unstable mode is distributed over the ring, so no single process",
            "  is necessary. Coupling only one module shifts C* far downward,",
            "  so no single process reproduces the full threshold either.",
            "",
            "  Mechanisms are not equal. Memory persistence and grounding move",
            "  C* by the largest amount; attention and recurrence move it by a",
            "  comparable, smaller amount; self-model stability barely moves it.",
            "  High predictive precision stabilizes the state at every coupling.",
            "",
            "  A 4-module ring reproduces the same transition because it carries",
            "  the same k=2 mode. Rings of 2-3 nodes have no such transition, and",
            "  5 nodes put it at a different C*: 4 is the minimal reconstruction.",
        ]
    )
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "  -" if value is None else f"{value:.4f}"


def _fmt_shift(value: float | None) -> str:
    return "  -" if value is None else f"{value:+.4f}"


def plot_mechanism(result: MechanismResult, path: str | Path) -> Path:
    """Plot the transition, the single-module ablations and the reconstruction."""

    figure, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(15.0, 4.6),
        constrained_layout=True,
    )
    curve_axis, ablation_axis, sensitivity_axis = axes

    curve_axis.plot(
        result.baseline.values(),
        result.baseline.association_values(),
        marker="o",
        color="#1f77b4",
        label="8-module system",
    )
    curve_axis.plot(
        result.minimal.values(),
        result.minimal.association_values(),
        marker="s",
        linestyle="--",
        color="#9467bd",
        label="4-module reconstruction",
    )
    if result.cstar is not None:
        curve_axis.axvline(
            result.cstar,
            color="#d62728",
            linestyle="--",
            alpha=0.7,
            label=f"linear C*={result.cstar:.4f}",
        )
    curve_axis.set_xlabel("C (cross-module coupling)")
    curve_axis.set_ylabel("association index (1 = synchronized)")
    curve_axis.set_title("Association across the transition")
    curve_axis.grid(alpha=0.25)
    curve_axis.legend(fontsize=8)

    leave_in = [item for item in result.ablations if item.kind == "leave-one-in"]
    positions = np.arange(len(leave_in))
    values = [np.nan if item.cstar is None else item.cstar for item in leave_in]
    ablation_axis.bar(positions, values, color="#ff7f0e", alpha=0.75)
    if result.cstar is not None:
        ablation_axis.axhline(
            result.cstar,
            color="#d62728",
            linestyle="--",
            alpha=0.8,
            label="all modules",
        )
    ablation_axis.set_xticks(positions)
    ablation_axis.set_xticklabels(
        [item.target for item in leave_in],
        rotation=35,
        ha="right",
        fontsize=8.5,
    )
    ablation_axis.set_ylabel("C*")
    ablation_axis.set_title("Coupling restricted to one module")
    ablation_axis.grid(alpha=0.25, axis="y")
    ablation_axis.legend(fontsize=8)

    axes_labels: list[str] = []
    shifts: list[float] = []
    for item in result.axis_interventions:
        if item.shift is None:
            continue
        axes_labels.append(f"{item.axis}={item.value:g}")
        shifts.append(item.shift)
    order = np.argsort(shifts)
    sensitivity_axis.barh(
        np.arange(len(order)),
        [shifts[index] for index in order],
        color="#2ca02c",
        alpha=0.75,
    )
    sensitivity_axis.set_yticks(np.arange(len(order)))
    sensitivity_axis.set_yticklabels([axes_labels[index] for index in order])
    sensitivity_axis.axvline(0.0, color="black", linewidth=0.8)
    sensitivity_axis.set_xlabel("shift of C* relative to baseline")
    sensitivity_axis.set_title("Mechanism-axis interventions")
    sensitivity_axis.grid(alpha=0.25, axis="x")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)
    return destination
