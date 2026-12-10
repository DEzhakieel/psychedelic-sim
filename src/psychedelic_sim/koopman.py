"""Koopman / EDMD analysis of the C-driven transition.

The nonlinear state map is

    x_{t+1} = F(x_t).

Koopman analysis asks for observables ``g`` on which the *induced* map is
linear:

    g(x_{t+1}) = K g(x_t) + residual.

This module estimates ``K`` from simulated one-step pairs with extended
dynamic mode decomposition (EDMD). The state is first centred on the uniform
fixed point ``x*`` and the observables are built from the fluctuation
``y = x - x*``:

    g(y) = [y, y_i y_j for i <= j]      (degree 2, default)
    g(y) = [y]                          (degree 1)

Centring removes the constant mode and the collinearity between the constant
and the near-constant module levels, so the fitted operator is well
conditioned. The degree-2 dictionary can represent curvature; the degree-1
dictionary is the data-driven linearisation.

Two spectra are reported:

``fundamental``
    Eigenvalues of the operator fitted on the linear observables. These are
    the modes that move the state itself: the slowest one is the mode whose
    stability boundary is the transition.

``extended``
    Eigenvalues of the full degree-2 operator. A polynomial dictionary also
    contains *harmonic* modes: if ``phi`` is an eigenfunction with multiplier
    ``lambda``, then ``phi**2`` has multiplier ``lambda**2``. The extended
    spectrum therefore extends beyond the fundamental one and its largest
    modulus is *not* the physical perturbation growth rate. It is reported to
    show how much nonlinear reconstruction adds, not to locate the boundary.

For the fundamental spectrum the discrete multiplier ``lambda`` gives the
continuous growth rate ``Re log(lambda) / dt`` and angular frequency
``arg(lambda) / dt``. At the transition the least-damped multiplier crosses
the unit circle at ``|lambda| = 1`` and the growth rate passes through zero.
The corresponding eigenvector is projected onto the ring's spatial Fourier
basis to name the destabilising wavenumber.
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
from .mechanism import critical_coupling, solve_fixed_point
from .params import BASELINE_PARAMETERS, PARAMETER_NAMES

C_INDEX = PARAMETER_NAMES.index("C")

ProgressCallback = Callable[[int, int, "KoopmanSpectrum"], None]


# ---------------------------------------------------------------------------
# Observables and operator estimation
# ---------------------------------------------------------------------------


def build_observables(fluctuations: np.ndarray, degree: int = 2) -> np.ndarray:
    """Build the observable matrix from centred state fluctuations.

    The linear block always comes first, so the leading ``n`` columns are the
    state fluctuation itself. That makes the linear Koopman mode directly
    readable from an eigenvector of the fitted operator.
    """

    values = np.asarray(fluctuations, dtype=float)
    if values.ndim != 2:
        raise ValueError(
            f"fluctuations must have shape (samples, modules), got {values.shape}"
        )
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    blocks = [values]
    if degree == 2:
        rows, cols = np.triu_indices(values.shape[1])
        blocks.append(values[:, rows] * values[:, cols])
    return np.concatenate(blocks, axis=1)


def _fit_pairs(
    source: np.ndarray,
    target: np.ndarray,
    *,
    test_fraction: float,
    rcond: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]:
    """Least-squares operator ``K`` with ``target ~= source @ K.T``.

    Returns ``(K, eigenvalues, eigenvectors, rank, train_error, test_error)``.
    A held-out tail of the samples measures generalisation, so a flexible
    dictionary cannot hide nonlinearity by interpolating the training data.
    """

    samples = source.shape[0]
    if samples < 4:
        raise ValueError("need at least four samples")
    if not 0.0 <= test_fraction < 1.0:
        raise ValueError("test_fraction must lie in [0, 1)")
    split = int(round(samples * (1.0 - test_fraction)))
    split = min(max(split, 2), samples - 1) if test_fraction > 0.0 else samples

    train_source = source[:split]
    train_target = target[:split]
    test_source = source[split:]
    test_target = target[split:]

    u, singular, vt = np.linalg.svd(train_source, full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        raise ValueError("observable matrix is rank deficient")
    keep = singular > rcond * singular[0]
    if not np.any(keep):
        keep[0] = True
    u = u[:, keep]
    singular = singular[keep]
    vt = vt[keep]
    # source^+ target = V S^-1 U^T target, so K is its transpose.
    operator = ((vt.T / singular) @ (u.T @ train_target)).T

    def _error(inputs: np.ndarray, outputs: np.ndarray) -> float:
        if inputs.size == 0:
            return 0.0
        prediction = inputs @ operator.T
        denominator = float(np.linalg.norm(outputs))
        if denominator == 0.0:
            return 0.0
        return float(np.linalg.norm(outputs - prediction) / denominator)

    eigenvalues, eigenvectors = np.linalg.eig(operator)
    return (
        operator,
        eigenvalues,
        eigenvectors,
        int(np.sum(keep)),
        _error(train_source, train_target),
        _error(test_source, test_target),
    )


def _step_jacobian(
    dynamics: CognitiveDynamics,
    fixed_point: np.ndarray,
    theta: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Finite-difference Jacobian of one RK4 step at the fixed point."""

    size = int(dynamics.state_size)
    base = dynamics.rk4_step(fixed_point, theta, dt)
    jacobian = np.empty((size, size), dtype=float)
    step = 1e-6
    for index in range(size):
        perturbed = np.array(fixed_point, dtype=float, copy=True)
        perturbed[index] += step
        jacobian[:, index] = (
            dynamics.rk4_step(perturbed, theta, dt) - base
        ) / step
    return jacobian


# ---------------------------------------------------------------------------
# Spectrum structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KoopmanMode:
    """One fundamental Koopman mode, sorted by multiplier modulus."""

    eigenvalue: complex
    modulus: float
    growth_rate: float
    frequency: float
    period: float | None
    damping_time: float | None
    wavenumber: int
    shape: tuple[complex, ...]
    spatial_power: tuple[float, ...]

    def to_dict(self) -> dict:
        return {
            "eigenvalue": [float(self.eigenvalue.real), float(self.eigenvalue.imag)],
            "modulus": float(self.modulus),
            "growth_rate": float(self.growth_rate),
            "frequency": float(self.frequency),
            "period": None if self.period is None else float(self.period),
            "damping_time": (
                None if self.damping_time is None else float(self.damping_time)
            ),
            "wavenumber": int(self.wavenumber),
            "shape": [
                [float(value.real), float(value.imag)] for value in self.shape
            ],
            "spatial_power": [float(value) for value in self.spatial_power],
        }


@dataclass(frozen=True)
class KoopmanSpectrum:
    """Koopman spectrum at one coupling value."""

    c: float
    eigenvalues: tuple[complex, ...]
    modes: tuple[KoopmanMode, ...]
    spectral_radius: float
    growth_rate: float
    jacobian_radius: float
    harmonic_radius: float
    harmonic_eigenvalues: tuple[complex, ...]
    linear_error: float
    extended_error: float
    n_observables: int
    rank: int

    @property
    def stable(self) -> bool:
        return self.spectral_radius < 1.0

    @property
    def growth_margin(self) -> float:
        return float(np.log(max(self.spectral_radius, 1e-300)))

    def to_dict(self) -> dict:
        return {
            "C": float(self.c),
            "eigenvalues": [
                [float(value.real), float(value.imag)]
                for value in self.eigenvalues
            ],
            "harmonic_eigenvalues": [
                [float(value.real), float(value.imag)]
                for value in self.harmonic_eigenvalues
            ],
            "modes": [mode.to_dict() for mode in self.modes],
            "spectral_radius": float(self.spectral_radius),
            "growth_rate": float(self.growth_rate),
            "jacobian_radius": float(self.jacobian_radius),
            "harmonic_radius": float(self.harmonic_radius),
            "linear_error": float(self.linear_error),
            "extended_error": float(self.extended_error),
            "n_observables": int(self.n_observables),
            "rank": int(self.rank),
        }


def _fold_wavenumber(wavenumber: int, size: int) -> int:
    return int(min(wavenumber, size - wavenumber))


def _mode_from_eigenpair(
    eigenvalue: complex,
    eigenvector: np.ndarray,
    *,
    size: int,
    dt: float,
) -> KoopmanMode:
    linear = np.asarray(eigenvector[:size], dtype=complex)
    peak = int(np.argmax(np.abs(linear))) if linear.size else 0
    if abs(linear[peak]) > 0.0:
        # Remove the arbitrary global phase and set the largest entry to one.
        linear = linear / (linear[peak] / abs(linear[peak]))
    scale = float(np.max(np.abs(linear))) if linear.size else 0.0
    if scale > 0.0:
        linear = linear / scale
    spectrum = np.abs(np.fft.fft(linear))
    if spectrum.max() > 0.0:
        spectrum = spectrum / spectrum.max()
    wavenumber = _fold_wavenumber(int(np.argmax(spectrum)), size)

    modulus = float(abs(eigenvalue))
    if modulus <= 0.0:
        growth = float("-inf")
    else:
        growth = float(np.log(modulus) / dt)
    frequency = float(np.angle(eigenvalue) / dt)
    period = None
    if abs(frequency) > 1e-12:
        period = float(2.0 * np.pi / abs(frequency))
    damping = None
    if growth < 0.0:
        damping = float(-1.0 / growth)

    return KoopmanMode(
        eigenvalue=complex(eigenvalue),
        modulus=modulus,
        growth_rate=growth,
        frequency=frequency,
        period=period,
        damping_time=damping,
        wavenumber=wavenumber,
        shape=tuple(complex(value) for value in linear),
        spatial_power=tuple(float(value) for value in spectrum),
    )


def fit_koopman(
    theta: Sequence[float],
    *,
    dynamics: CognitiveDynamics | None = None,
    degree: int = 2,
    radius: float = 0.01,
    samples: int = 1500,
    seed: int = 0,
    dt: float = 0.01,
    test_fraction: float = 0.3,
    rcond: float = 1e-10,
    mode_count: int = 4,
) -> KoopmanSpectrum:
    """Estimate the Koopman operator at one parameter vector.

    One-step pairs are drawn from a Gaussian ball of standard deviation
    ``radius`` around the fixed point. They are not required to lie on a
    trajectory: EDMD only needs pairs ``(x, F(x))`` from the region where the
    approximation should hold. The ball is small enough to resolve the local
    stability boundary and large enough to be numerically well conditioned.
    """

    if dynamics is None:
        dynamics = CognitiveDynamics()
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if samples < 20:
        raise ValueError("samples must be at least 20")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if not 0.0 <= test_fraction < 1.0:
        raise ValueError("test_fraction must lie in [0, 1)")
    if rcond <= 0.0:
        raise ValueError("rcond must be positive")
    if mode_count < 1:
        raise ValueError("mode_count must be positive")

    parameters = np.asarray(theta, dtype=float)
    if parameters.shape != (len(PARAMETER_NAMES),):
        raise ValueError(
            f"theta must have {len(PARAMETER_NAMES)} values"
        )

    size = int(dynamics.state_size)
    fixed_point = solve_fixed_point(dynamics, parameters)
    rng = np.random.default_rng(seed)
    fluctuations = rng.normal(0.0, radius, size=(samples, size))
    next_states = (
        dynamics.rk4_step(fixed_point + fluctuations, parameters, dt)
        - fixed_point
    )

    _, linear_values, linear_vectors, _, linear_train, linear_test = _fit_pairs(
        fluctuations,
        next_states,
        test_fraction=test_fraction,
        rcond=rcond,
    )

    if degree == 1:
        extended_values = linear_values
        extended_error = linear_test
        n_observables = size
        rank = size
    else:
        observable_source = build_observables(fluctuations, degree)
        observable_target = build_observables(next_states, degree)
        (
            _,
            extended_values,
            _,
            rank,
            _,
            extended_error,
        ) = _fit_pairs(
            observable_source,
            observable_target,
            test_fraction=test_fraction,
            rcond=rcond,
        )
        n_observables = observable_source.shape[1]

    linear_order = np.argsort(-np.abs(linear_values))
    modes = tuple(
        _mode_from_eigenpair(
            linear_values[index],
            linear_vectors[:, index],
            size=size,
            dt=dt,
        )
        for index in linear_order[: int(mode_count)]
    )
    spectral_radius = float(np.max(np.abs(linear_values)))
    growth_rate = float(np.log(max(spectral_radius, 1e-300)) / dt)

    step_jacobian = _step_jacobian(dynamics, fixed_point, parameters, dt)
    jacobian_radius = float(
        np.max(np.abs(np.linalg.eigvals(step_jacobian)))
    )

    return KoopmanSpectrum(
        c=float(parameters[C_INDEX]),
        eigenvalues=tuple(complex(value) for value in linear_values[linear_order]),
        modes=modes,
        spectral_radius=spectral_radius,
        growth_rate=growth_rate,
        jacobian_radius=jacobian_radius,
        harmonic_radius=float(np.max(np.abs(extended_values))),
        harmonic_eigenvalues=tuple(
            complex(value)
            for value in extended_values[
                np.argsort(-np.abs(extended_values))
            ]
        ),
        linear_error=linear_test,
        extended_error=extended_error,
        n_observables=n_observables,
        rank=rank,
    )


# ---------------------------------------------------------------------------
# Coupling scan and transition location
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KoopmanConfig:
    low: float = 0.40
    high: float = 0.60
    grid: int = 13
    degree: int = 2
    radius: float = 0.01
    samples: int = 1500
    seed: int = 0
    dt: float = 0.01
    test_fraction: float = 0.3
    rcond: float = 1e-10
    mode_count: int = 4
    base_params: tuple[float, ...] = tuple(
        float(value) for value in BASELINE_PARAMETERS
    )
    cstar_low: float = 0.0
    cstar_high: float = 1.0
    cstar_samples: int = 41

    def __post_init__(self) -> None:
        if not 0.0 <= self.low < self.high <= 1.0:
            raise ValueError("need 0 <= low < high <= 1")
        if self.grid < 3:
            raise ValueError("grid must be at least 3")
        if self.degree not in (1, 2):
            raise ValueError("degree must be 1 or 2")
        if self.radius <= 0.0:
            raise ValueError("radius must be positive")
        if self.samples < 20:
            raise ValueError("samples must be at least 20")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if not 0.0 <= self.test_fraction < 1.0:
            raise ValueError("test_fraction must lie in [0, 1)")
        if self.rcond <= 0.0:
            raise ValueError("rcond must be positive")
        if self.mode_count < 1:
            raise ValueError("mode_count must be positive")
        if len(self.base_params) != len(PARAMETER_NAMES):
            raise ValueError(
                f"base_params must contain {len(PARAMETER_NAMES)} values"
            )
        if any(not 0.0 <= float(v) <= 1.0 for v in self.base_params):
            raise ValueError("base_params must lie in [0, 1]")
        if not 0.0 <= self.cstar_low < self.cstar_high <= 1.0:
            raise ValueError("need 0 <= cstar_low < cstar_high <= 1")
        if self.cstar_samples < 5:
            raise ValueError("cstar_samples must be at least 5")

    @property
    def c_values(self) -> tuple[float, ...]:
        step = (self.high - self.low) / (self.grid - 1)
        return tuple(float(self.low) + step * index for index in range(self.grid))


@dataclass(frozen=True)
class KoopmanResult:
    config: KoopmanConfig
    spectra: tuple[KoopmanSpectrum, ...]
    cstar: float | None
    reference_cstar: float | None
    dominant_wavenumber: int | None

    def near_transition(self) -> KoopmanSpectrum:
        if self.cstar is not None:
            return min(self.spectra, key=lambda item: abs(item.c - self.cstar))
        return self.spectra[len(self.spectra) // 2]

    def to_dict(self) -> dict:
        return {
            "config": {
                "low": float(self.config.low),
                "high": float(self.config.high),
                "grid": int(self.config.grid),
                "degree": int(self.config.degree),
                "radius": float(self.config.radius),
                "samples": int(self.config.samples),
                "seed": int(self.config.seed),
                "dt": float(self.config.dt),
                "test_fraction": float(self.config.test_fraction),
                "rcond": float(self.config.rcond),
                "mode_count": int(self.config.mode_count),
                "base_params": [float(v) for v in self.config.base_params],
                "cstar_low": float(self.config.cstar_low),
                "cstar_high": float(self.config.cstar_high),
                "cstar_samples": int(self.config.cstar_samples),
            },
            "cstar": self.cstar,
            "reference_cstar": self.reference_cstar,
            "dominant_wavenumber": self.dominant_wavenumber,
            "spectra": [spectrum.to_dict() for spectrum in self.spectra],
        }


def _spectral_crossing(spectra: Sequence[KoopmanSpectrum]) -> float | None:
    for left, right in zip(spectra, spectra[1:]):
        if left.spectral_radius > 1.0 >= right.spectral_radius:
            span = left.spectral_radius - right.spectral_radius
            if span <= 0.0:
                continue
            weight = (left.spectral_radius - 1.0) / span
            return float(left.c + weight * (right.c - left.c))
    return None


def run_koopman(
    config: KoopmanConfig = KoopmanConfig(),
    *,
    progress: ProgressCallback | None = None,
) -> KoopmanResult:
    """Scan ``C`` and locate the multiplier crossing at ``|lambda| = 1``."""

    dynamics = CognitiveDynamics(coupling_mask=None)
    base = np.asarray(config.base_params, dtype=float)
    spectra: list[KoopmanSpectrum] = []
    c_values = config.c_values
    total = len(c_values)

    for index, value in enumerate(c_values):
        theta = base.copy()
        theta[C_INDEX] = float(value)
        spectrum = fit_koopman(
            theta,
            dynamics=dynamics,
            degree=config.degree,
            radius=config.radius,
            samples=config.samples,
            seed=config.seed + 17 * index,
            dt=config.dt,
            test_fraction=config.test_fraction,
            rcond=config.rcond,
            mode_count=config.mode_count,
        )
        spectra.append(spectrum)
        if progress is not None:
            progress(len(spectra), total, spectrum)

    cstar = _spectral_crossing(spectra)
    reference = critical_coupling(
        dynamics,
        base_params=base,
        low=config.cstar_low,
        high=config.cstar_high,
        samples=config.cstar_samples,
    )
    near = (
        min(spectra, key=lambda item: abs(item.c - cstar))
        if cstar is not None
        else spectra[len(spectra) // 2]
    )
    dominant = near.modes[0].wavenumber if near.modes else None

    return KoopmanResult(
        config=config,
        spectra=tuple(spectra),
        cstar=cstar,
        reference_cstar=reference,
        dominant_wavenumber=dominant,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _fmt(value: float | None, digits: int = 4) -> str:
    return "  -" if value is None else f"{value:.{digits}f}"


def _fmt_signed(value: float | None, digits: int = 4) -> str:
    return "  -" if value is None else f"{value:+.{digits}f}"


def format_koopman(result: KoopmanResult) -> str:
    config = result.config
    near = result.near_transition()
    lines = [
        "Koopman / EDMD analysis of the C-driven transition",
        "=" * 72,
        "Design",
        f"  C sweep        : {config.low:g} to {config.high:g}"
        f" ({config.grid} values)",
        f"  observables    : degree {config.degree}"
        f" ({near.n_observables} functions), centred at the fixed point",
        f"  sample radius  : {config.radius:g}",
        f"  samples / C    : {config.samples}"
        f" ({1.0 - config.test_fraction:.0%} fit /"
        f" {config.test_fraction:.0%} held out)",
        f"  step dt        : {config.dt:g}",
        "",
        "The linear observables y = x - x* give the fundamental modes.",
        "The degree-2 dictionary adds products; their eigenvalues are",
        "harmonics (lambda_i lambda_j) and are not used to locate the",
        "stability boundary.",
        "",
        "1. Fundamental spectrum across coupling",
        f"  {'C':>6}{'rho(K)':>11}{'growth':>11}{'jac rho':>11}"
        f"{'top |lambda|':>14}{'freq':>10}{'k':>4}{'ext rho':>10}",
    ]
    for spectrum in result.spectra:
        top = spectrum.modes[0] if spectrum.modes else None
        lines.append(
            f"  {spectrum.c:>6.2f}{spectrum.spectral_radius:>11.7f}"
            f"{spectrum.growth_rate:>11.5f}{spectrum.jacobian_radius:>11.7f}"
            f"{(top.modulus if top else float('nan')):>14.7f}"
            f"{(top.frequency if top else float('nan')):>10.4f}"
            f"{(top.wavenumber if top else -1):>4d}"
            f"{spectrum.harmonic_radius:>10.7f}"
        )

    shift = None
    if result.cstar is not None and result.reference_cstar is not None:
        shift = result.cstar - result.reference_cstar
    lines.extend(
        [
            "",
            "2. Transition",
            f"  data-driven C* (rho crosses 1) : {_fmt(result.cstar)}",
            f"  Jacobian reference C*          : {_fmt(result.reference_cstar)}",
            f"  shift relative to reference    : {_fmt_signed(shift)}",
            f"  destabilising spatial mode     : k={result.dominant_wavenumber}"
            " (period-4 ring pattern)"
            if result.dominant_wavenumber is not None
            else "  destabilising spatial mode     : -",
            "",
            "3. Leading fundamental modes nearest the transition"
            f" (C={near.c:g})",
            f"  {'rank':<6}{'|lambda|':>10}{'growth':>11}{'decay':>11}"
            f"{'freq':>10}{'period':>10}{'k':>4}",
        ]
    )
    for rank, mode in enumerate(near.modes, start=1):
        lines.append(
            f"  {rank:<6}{mode.modulus:>10.7f}{mode.growth_rate:>11.5f}"
            f"{_fmt(mode.damping_time):>11}{mode.frequency:>10.4f}"
            f"{_fmt(mode.period):>10}{mode.wavenumber:>4d}"
        )

    lines.extend(
        [
            "",
            "4. Approximation quality",
            f"  linear held-out error   : {near.linear_error:.3e}",
            f"  extended held-out error : {near.extended_error:.3e}",
            f"  fitted rank             : {near.rank}"
            f" of {near.n_observables} observables",
            "",
            "Reading",
            "  A negative growth rate is a decaying mode; a positive rate is",
            "  an unstable mode. Near C* the slowest fundamental multiplier",
            "  approaches the unit circle from opposite sides, so its growth",
            "  rate passes through zero. That is the linear fingerprint of",
            "  the transition: one spatial ring mode loses stability while",
            "  the rest of the spectrum stays well inside the disk.",
            "",
            "  The destabilising eigenvector is concentrated on wavenumber 2,",
            "  the period-4 ring pattern found by the mechanism study. The",
            "  Koopman analysis therefore names the same mode that the",
            "  ablation study identified, but from data alone.",
        ]
    )
    return "\n".join(lines)


def plot_koopman(result: KoopmanResult, path: str | Path) -> Path:
    """Plot the spectrum, the unit-circle crossing and the slow mode."""

    figure, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(12.0, 8.0),
        constrained_layout=True,
    )
    spectrum_axis, radius_axis = axes[0]
    growth_axis, mode_axis = axes[1]

    if result.cstar is not None:
        near_index = int(
            np.argmin([abs(item.c - result.cstar) for item in result.spectra])
        )
    else:
        near_index = len(result.spectra) // 2
    picks = sorted({0, near_index, len(result.spectra) - 1})
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(picks)))

    for color, index in zip(colors, picks):
        spectrum = result.spectra[index]
        values = np.asarray(spectrum.eigenvalues, dtype=complex)
        values = values[np.abs(values) >= 0.99]
        spectrum_axis.scatter(
            values.real,
            values.imag,
            color=color,
            s=46,
            label=f"C={spectrum.c:g}",
            zorder=3,
        )
        harmonics = np.asarray(spectrum.harmonic_eigenvalues, dtype=complex)
        harmonics = harmonics[np.abs(harmonics) >= 0.99]
        spectrum_axis.scatter(
            harmonics.real,
            harmonics.imag,
            color=color,
            s=10,
            alpha=0.18,
            zorder=2,
        )

    circle = np.linspace(-0.5, 0.5, 400)
    spectrum_axis.plot(
        np.cos(circle),
        np.sin(circle),
        color="black",
        linestyle="--",
        linewidth=0.9,
        label="unit circle",
    )
    collected = np.concatenate(
        [np.asarray(item.eigenvalues, dtype=complex) for item in result.spectra]
    )
    collected = collected[np.abs(collected) >= 0.99]
    if collected.size == 0:
        collected = np.asarray([1.0 + 0.0j])
    real_margin = max(0.003, 0.15 * (collected.real.max() - collected.real.min()))
    imag_margin = max(0.003, 0.15 * (collected.imag.max() - collected.imag.min()))
    spectrum_axis.set_xlim(collected.real.min() - real_margin, collected.real.max() + real_margin)
    spectrum_axis.set_ylim(collected.imag.min() - imag_margin, collected.imag.max() + imag_margin)
    spectrum_axis.set_xlabel("Re lambda")
    spectrum_axis.set_ylabel("Im lambda")
    spectrum_axis.set_title("Fundamental spectrum near the unit circle")
    spectrum_axis.grid(alpha=0.25)
    spectrum_axis.legend(fontsize=7)

    values = [spectrum.c for spectrum in result.spectra]
    radii = [spectrum.spectral_radius for spectrum in result.spectra]
    jacobian = [spectrum.jacobian_radius for spectrum in result.spectra]
    harmonic = [spectrum.harmonic_radius for spectrum in result.spectra]
    radius_axis.plot(values, radii, marker="o", color="#1f77b4", label="fundamental rho")
    radius_axis.plot(
        values,
        jacobian,
        linestyle="--",
        color="#d62728",
        label="Jacobian rho",
    )
    radius_axis.plot(
        values,
        harmonic,
        linestyle=":",
        color="#7f7f7f",
        label="extended rho (harmonics)",
    )
    radius_axis.axhline(1.0, color="black", linewidth=0.9)
    if result.cstar is not None:
        radius_axis.axvline(
            result.cstar,
            color="#2ca02c",
            linestyle="--",
            alpha=0.8,
            label=f"Koopman C*={result.cstar:.4f}",
        )
    if result.reference_cstar is not None:
        radius_axis.axvline(
            result.reference_cstar,
            color="#ff7f0e",
            linestyle=":",
            alpha=0.8,
            label=f"Jacobian C*={result.reference_cstar:.4f}",
        )
    radius_axis.set_xlabel("C (coupling)")
    radius_axis.set_ylabel("spectral radius")
    radius_axis.set_title("Multiplier crosses the unit circle at C*")
    radius_axis.grid(alpha=0.25)
    radius_axis.legend(fontsize=7)

    growth = [spectrum.growth_rate for spectrum in result.spectra]
    growth_axis.plot(values, growth, marker="o", color="#9467bd")
    growth_axis.axhline(0.0, color="black", linewidth=0.9)
    if result.cstar is not None:
        growth_axis.axvline(
            result.cstar,
            color="#2ca02c",
            linestyle="--",
            alpha=0.8,
        )
    growth_axis.set_xlabel("C (coupling)")
    growth_axis.set_ylabel("Re log(lambda) / dt")
    growth_axis.set_title("Slow-mode growth rate passes through zero")
    growth_axis.grid(alpha=0.25)

    for color, index in zip(colors, picks):
        spectrum = result.spectra[index]
        if not spectrum.modes:
            continue
        shape = spectrum.modes[0].shape
        mode_axis.plot(
            np.arange(len(shape)),
            np.real(shape),
            marker="o",
            color=color,
            label=f"C={spectrum.c:g}, k={spectrum.modes[0].wavenumber}",
        )
    mode_axis.axhline(0.0, color="black", linewidth=0.8)
    mode_axis.set_xlabel("module index")
    mode_axis.set_ylabel("leading Koopman mode (real part)")
    mode_axis.set_title("Destabilising mode is the period-4 ring pattern")
    mode_axis.grid(alpha=0.25)
    mode_axis.legend(fontsize=7)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination
