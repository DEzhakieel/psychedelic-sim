"""Scale-free EEG features and the simulator's matching observables.

The simulator is an abstract dynamical system: its time unit is not seconds and
its eight processes are not scalp electrodes. Comparing raw band powers between
the two would therefore be meaningless. Instead both modalities are reduced to
*scale-free* descriptors:

``spectral_entropy``
    Normalised Shannon entropy of the power spectrum. High values mean power is
    spread over many frequencies (a flat, diverse spectrum).

``spectral_flatness``
    Geometric-to-arithmetic mean ratio of the power spectrum, in ``[0, 1]``.
    White noise is close to one; a sharp peak is close to zero.

``aperiodic_exponent``
    Positive slope of the log-log power spectrum (the "1/f" exponent). Larger
    values mean a steeper, more inhibited spectrum; smaller values mean a
    flatter spectrum.

``lz_complexity``
    Lempel-Ziv (LZ76) complexity of the median-binarised signal, normalised so
    that random sequences approach one and constant sequences approach zero.

``global_coherence``
    Mean imaginary coherence across channel pairs. Imaginary coherence ignores
    zero-lag mixing, so it is less sensitive to volume conduction than raw
    coherence.

``within_between_ratio``
    Mean imaginary coherence inside regions divided by the mean between
    regions. Values above one indicate segregation.

``relative_low_power`` / ``relative_high_power``
    Fraction of spectral power below half, and above one-and-a-half times, the
    spectral median frequency. Both are scale-free.

``lag1_autocorrelation``
    Mean lag-one autocorrelation of the channels. Higher values mean slower,
    more persistent dynamics.

The mapping from these observables to the ten control axes is documented in
:data:`AXIS_FEATURES`. Axes without a direct observable are held at their prior
during fitting (see :mod:`psychedelic_sim.fitting`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.signal import hilbert, welch

from .dynamics import CognitiveDynamics
from .params import BASELINE_PARAMETERS, PARAMETER_NAMES

#: Scale-free features shared by EEG recordings and simulator trajectories.
FEATURE_NAMES: tuple[str, ...] = (
    "spectral_entropy",
    "spectral_flatness",
    "aperiodic_exponent",
    "lz_complexity",
    "global_coherence",
    "within_between_ratio",
    "relative_low_power",
    "relative_high_power",
    "lag1_autocorrelation",
)

#: EEG feature -> (axis, sign, weight). A positive sign means the feature is
#: expected to rise with the axis. ``S`` is self-model *stability*, so higher
#: entropy or complexity indicates a *lower* S (negative sign).
AXIS_FEATURES: dict[str, tuple[tuple[str, float, float], ...]] = {
    "P": (("aperiodic_exponent", +1.0, 1.0),),
    "E": (("relative_high_power", +1.0, 1.0),),
    "C": (
        ("global_coherence", +1.0, 1.0),
        ("within_between_ratio", -1.0, 0.5),
    ),
    "A": (("relative_low_power", -1.0, 1.0),),
    "S": (
        ("spectral_entropy", -1.0, 1.0),
        ("lz_complexity", -1.0, 0.7),
    ),
    "N": (("spectral_flatness", +1.0, 0.7),),
}

#: Axes that the EEG observables do not constrain directly. They stay at their
#: literature prior during the fit and are reported as fixed.
FIXED_AXES: tuple[str, ...] = ("G", "M", "R", "T")

#: Per-feature weights in the fit objective. Coherence-derived features are
#: noisier in short recordings, so they receive a smaller weight.
FEATURE_WEIGHTS: dict[str, float] = {
    "spectral_entropy": 1.0,
    "spectral_flatness": 0.5,
    "aperiodic_exponent": 1.0,
    "lz_complexity": 0.8,
    "global_coherence": 1.0,
    "within_between_ratio": 0.5,
    "relative_low_power": 1.0,
    "relative_high_power": 1.0,
    # Autocorrelation is retained as a diagnostic but is nearly saturated for
    # the simulator's smooth trajectories, so it is not used in the fit.
    "lag1_autocorrelation": 0.0,
}

#: Frequencies (Hz) used for the spectral shape fits on real EEG.
EEG_BAND = (1.0, 45.0)

#: Minimum standard deviation used when standardising a feature. Prevents a
#: near-constant placebo recording from producing enormous z scores.
_MIN_SCALE = 1e-3


@dataclass(frozen=True)
class FeatureSet:
    """A named set of scale-free features; missing values are ``None``."""

    values: Mapping[str, float | None]

    def get(self, name: str) -> float | None:
        value = self.values.get(name)
        if value is None:
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    def available(self) -> dict[str, float]:
        return {name: float(value) for name, value in self.values.items() if value is not None}

    def as_array(self, names: Sequence[str] = FEATURE_NAMES) -> np.ndarray:
        return np.array(
            [np.nan if self.get(name) is None else float(self.get(name)) for name in names],
            dtype=float,
        )

    def as_dict(self) -> dict[str, float | None]:
        return {name: self.get(name) for name in FEATURE_NAMES}


# ---------------------------------------------------------------------------
# Spectral and complexity primitives
# ---------------------------------------------------------------------------


def spectral_shape(freqs: np.ndarray, psd: np.ndarray) -> FeatureSet:
    """Compute the PSD-only features from a one-sided power spectrum."""

    frequency = np.asarray(freqs, dtype=float).reshape(-1)
    power = np.asarray(psd, dtype=float).reshape(-1)
    if frequency.shape != power.shape:
        raise ValueError("freqs and psd must have the same shape")
    if power.size < 4 or not np.all(np.isfinite(power)):
        return FeatureSet({})
    power = np.clip(power, 0.0, None)
    total = float(power.sum())
    if total <= 0.0:
        return FeatureSet({})

    probability = power / total
    entropy = float(-np.sum(probability * np.log2(probability + 1e-15)))
    entropy /= math.log2(probability.size) if probability.size > 1 else 1.0

    positive = power[power > 0.0]
    flatness = float(0.0)
    if positive.size:
        geometric = float(np.exp(np.mean(np.log(positive))))
        arithmetic = float(np.mean(positive))
        flatness = 0.0 if arithmetic <= 0.0 else min(1.0, geometric / arithmetic)

    # Log-log slope over the usable band. A positive exponent means steeper
    # than 1/f (more inhibition); a value near zero means a flat spectrum.
    band = (frequency >= 1.0) & (frequency <= 45.0) & (power > 0.0)
    exponent = float("nan")
    if int(band.sum()) >= 4:
        slope = np.polyfit(np.log10(frequency[band]), np.log10(power[band]), 1)[0]
        exponent = float(np.clip(-slope, 0.0, 4.0))

    # Scale-free low/high split around the spectral median frequency.
    order = np.argsort(frequency)
    frequency = frequency[order]
    probability = probability[order]
    cumulative = np.cumsum(probability)
    median_index = int(np.searchsorted(cumulative, 0.5))
    median_index = min(max(median_index, 0), frequency.size - 1)
    median_frequency = float(frequency[median_index])
    if median_frequency <= 0.0:
        low = high = float("nan")
    else:
        low = float(probability[frequency <= 0.5 * median_frequency].sum())
        high = float(probability[frequency >= 1.5 * median_frequency].sum())

    return FeatureSet(
        {
            "spectral_entropy": float(entropy),
            "spectral_flatness": float(flatness),
            "aperiodic_exponent": exponent,
            "relative_low_power": low,
            "relative_high_power": high,
        }
    )


def lz76(sequence: Sequence[int] | np.ndarray) -> int:
    """Lempel-Ziv complexity (LZ76) of a binary sequence.

    Each phrase is the shortest prefix of the remaining sequence that has not
    appeared earlier in the sequence. This exhaustive-history parsing is the
    original LZ76 definition; it is also much faster in Python than the
    commonly copied phrase-boundary variant because substring search runs in
    C. The input is expected to be binary, but any truthy values work.
    """

    symbols = "".join(
        "1" if bool(value) else "0"
        for value in np.asarray(sequence).reshape(-1)
    )
    n = len(symbols)
    if n == 0:
        return 0
    index = 0
    complexity = 0
    while index < n:
        length = 1
        while (
            index + length <= n
            and symbols[index : index + length] in symbols[:index]
        ):
            length += 1
        index += length
        complexity += 1
    return int(complexity)


def normalized_lz(sequence: Sequence[int] | np.ndarray) -> float:
    """LZ76 normalised so random binary sequences approach one."""

    symbols = np.asarray(sequence).reshape(-1)
    n = int(symbols.size)
    if n < 4:
        return 0.0
    complexity = lz76(symbols)
    denominator = n / math.log2(n)
    return float(min(1.0, complexity / denominator)) if denominator > 0 else 0.0


def binarize(series: np.ndarray) -> np.ndarray:
    values = np.asarray(series, dtype=float).reshape(-1)
    if values.size == 0:
        return values.astype(np.int8)
    median = float(np.median(values))
    return (values > median).astype(np.int8)


def imaginary_coherence_matrix(data: np.ndarray) -> np.ndarray:
    """Imaginary coherence matrix for columns of ``data``.

    ``data`` should be a ``(samples, channels)`` array of band-limited signals.
    The diagonal is set to one.
    """

    values = np.asarray(data, dtype=float)
    if values.ndim != 2:
        raise ValueError("data must be 2D (samples, channels)")
    if values.shape[0] < 8:
        raise ValueError("need at least eight samples")
    analytic = hilbert(values, axis=0)
    # Pairwise imaginary part of the cross-spectrum, normalised by the
    # geometric mean power of the two channels.
    cross = np.einsum("ti,tj->ij", analytic, np.conjugate(analytic), optimize=True)
    power = np.real(np.einsum("ti,ti->i", analytic, np.conjugate(analytic)))
    denominator = np.sqrt(np.outer(power, power))
    denominator[denominator <= 0.0] = np.inf
    coherence = np.abs(np.imag(cross)) / denominator
    coherence = np.clip(coherence, 0.0, 1.0)
    np.fill_diagonal(coherence, 1.0)
    return coherence


def _mean_offdiag(matrix: np.ndarray) -> float:
    values = np.asarray(matrix, dtype=float)
    n = values.shape[0]
    if n < 2:
        return 0.0
    mask = ~np.eye(n, dtype=bool)
    return float(values[mask].mean())


def _subset_indices(count: int, limit: int) -> np.ndarray:
    """Evenly spaced channel indices so pair matrices stay tractable."""

    if count <= limit:
        return np.arange(count, dtype=int)
    return np.linspace(0, count - 1, limit, dtype=int)


def _subset_channels(data: np.ndarray, limit: int = 32) -> np.ndarray:
    values = np.asarray(data, dtype=float)
    return values[:, _subset_indices(values.shape[1], limit)]


# ---------------------------------------------------------------------------
# Region helpers
# ---------------------------------------------------------------------------


def region_for_channel(name: str) -> str:
    """Map a 10-20 channel name to a coarse scalp region."""

    label = "".join(character for character in str(name).upper() if character.isalnum())
    for prefix in ("EEG", "EOG", "ECG", "EMG"):
        if label.startswith(prefix):
            label = label[len(prefix) :]
    if not label:
        return "other"
    # Frontopolar / anterior frontal.
    if label.startswith(("FP", "AF")):
        return "frontal"
    # Frontocentral channels are grouped with central cortex.
    if label.startswith(("FC",)):
        return "central"
    if label.startswith(("FT",)):
        return "temporal"
    if label.startswith(("F",)):
        return "frontal"
    if label.startswith(("CP",)):
        return "central"
    if label.startswith(("C",)):
        return "central"
    if label.startswith(("TP", "T")):
        return "temporal"
    if label.startswith(("PO", "O")):
        return "occipital"
    if label.startswith(("P",)):
        return "parietal"
    return "other"


def within_between_coherence_by_distance(
    coherence: np.ndarray, *, distance: int = 1
) -> float:
    """Ratio of near-neighbour to long-range coherence on an ordered ring."""

    values = np.asarray(coherence, dtype=float)
    n = values.shape[0]
    within: list[float] = []
    between: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            gap = min(abs(i - j), n - abs(i - j))
            if gap <= distance:
                within.append(float(values[i, j]))
            else:
                between.append(float(values[i, j]))
    if not within or not between:
        return float("nan")
    mean_between = float(np.mean(between))
    if mean_between <= 0.0:
        return float("nan")
    return float(np.mean(within) / mean_between)


def within_between_coherence(
    coherence: np.ndarray, regions: Sequence[str]
) -> float:
    """Ratio of mean within-region to mean between-region coherence."""

    values = np.asarray(coherence, dtype=float)
    labels = [str(region) for region in regions]
    if values.shape[0] != len(labels):
        raise ValueError("coherence size and region count differ")
    within: list[float] = []
    between: list[float] = []
    for i in range(values.shape[0]):
        for j in range(i + 1, values.shape[0]):
            if labels[i] == "other" or labels[j] == "other":
                continue
            if labels[i] == labels[j]:
                within.append(float(values[i, j]))
            else:
                between.append(float(values[i, j]))
    if not within or not between:
        return float("nan")
    mean_between = float(np.mean(between))
    if mean_between <= 0.0:
        return float("nan")
    return float(np.mean(within) / mean_between)


# ---------------------------------------------------------------------------
# Time-series features
# ---------------------------------------------------------------------------


def timeseries_features(
    data: np.ndarray,
    fs: float,
    *,
    regions: Sequence[str] | None = None,
    within_distance: int | None = None,
    band: tuple[float, float] = EEG_BAND,
    max_channels: int = 32,
    lz_max_samples: int = 2000,
) -> FeatureSet:
    """Compute all scale-free features from a ``(samples, channels)`` array.

    ``regions`` computes the within/between ratio for named scalp regions;
    ``within_distance`` does the same for an ordered ring of processes.
    """

    values = np.asarray(data, dtype=float)
    if values.ndim != 2:
        raise ValueError("data must be 2D (samples, channels)")
    if values.shape[0] < 64 or values.shape[1] < 1:
        raise ValueError("need at least 64 samples and one channel")
    if not np.all(np.isfinite(values)):
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

    # Z-score channels so the metrics are amplitude-invariant.
    centered = values - values.mean(axis=0, keepdims=True)
    scale = centered.std(axis=0, keepdims=True)
    scale[scale <= 0.0] = 1.0
    standardised = centered / scale

    nperseg = int(min(1024, max(128, standardised.shape[0] // 8)))
    freqs, psd = welch(standardised, fs=fs, nperseg=nperseg, axis=0)
    features = spectral_shape(freqs, psd.mean(axis=1)).values

    low, high = band
    band_mask = (freqs >= low) & (freqs <= high)
    if int(band_mask.sum()) >= 2:
        indices = _subset_indices(standardised.shape[1], max_channels)
        subset = standardised[:, indices]
        coherence = imaginary_coherence_matrix(subset)
        features["global_coherence"] = _mean_offdiag(coherence)
        if within_distance is not None:
            features["within_between_ratio"] = within_between_coherence_by_distance(
                coherence, distance=within_distance
            )
        elif regions is not None:
            selected = [list(regions)[index] for index in indices]
            features["within_between_ratio"] = within_between_coherence(
                coherence, selected
            )

    # LZ complexity is computed per channel on the median split and averaged.
    # A contiguous central window is used so the cost stays bounded and the
    # sequence length matches the simulator's sampling window.
    lz_data = standardised
    if 0 < lz_max_samples < lz_data.shape[0]:
        start = (lz_data.shape[0] - lz_max_samples) // 2
        lz_data = lz_data[start : start + lz_max_samples]
    lz_values = [
        normalized_lz(binarize(lz_data[:, index]))
        for index in range(lz_data.shape[1])
    ]
    features["lz_complexity"] = float(np.mean(lz_values))

    autocorrelations = []
    for index in range(standardised.shape[1]):
        series = standardised[:, index]
        if series.std() <= 0.0:
            continue
        autocorrelations.append(float(np.corrcoef(series[:-1], series[1:])[0, 1]))
    features["lag1_autocorrelation"] = (
        float(np.mean(autocorrelations)) if autocorrelations else float("nan")
    )

    return FeatureSet(features)


# ---------------------------------------------------------------------------
# Simulator observables
# ---------------------------------------------------------------------------


def simulate_observations(
    theta: Sequence[float],
    *,
    dynamics: CognitiveDynamics | None = None,
    seed: int = 0,
    dt: float = 0.01,
    settle_steps: int = 4000,
    sample_steps: int = 3000,
    n_starts: int = 2,
    initial_scale: float = 0.6,
) -> np.ndarray:
    """Settle and sample a ``(samples, processes)`` trajectory."""

    model = dynamics or CognitiveDynamics()
    parameters = np.asarray(theta, dtype=float).reshape(-1)
    if parameters.shape != (len(PARAMETER_NAMES),):
        raise ValueError(f"theta must have {len(PARAMETER_NAMES)} values")
    rng = np.random.default_rng(seed)
    initials = rng.normal(0.0, initial_scale, size=(max(1, n_starts), model.state_size))
    settled = model.integrate(initials, parameters, dt=dt, steps=settle_steps, rng=rng)
    state = settled[0].copy()
    samples = np.empty((sample_steps, model.state_size), dtype=float)
    for index in range(sample_steps):
        state = model.rk4_step(state, parameters, dt, rng=rng)
        samples[index] = state
    return samples


def simulator_features(
    theta: Sequence[float],
    *,
    dynamics: CognitiveDynamics | None = None,
    seed: int = 0,
    dt: float = 0.01,
    settle_steps: int = 4000,
    sample_steps: int = 3000,
) -> FeatureSet:
    """Compute the shared feature vector from the simulator's eight processes."""

    samples = simulate_observations(
        theta,
        dynamics=dynamics,
        seed=seed,
        dt=dt,
        settle_steps=settle_steps,
        sample_steps=sample_steps,
    )
    return timeseries_features(
        samples, fs=1.0 / dt, within_distance=1, max_channels=samples.shape[1]
    )


def baseline_parameters(noise: float = 0.15) -> np.ndarray:
    """Neutral control vector with a small stochastic component."""

    values = np.array(BASELINE_PARAMETERS, dtype=float, copy=True)
    values[PARAMETER_NAMES.index("N")] = float(noise)
    return values


def standardise_features(
    values: np.ndarray,
    *,
    center: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Standardise a feature matrix with a finite scale floor."""

    safe_scale = np.maximum(np.asarray(scale, dtype=float), _MIN_SCALE)
    return (np.asarray(values, dtype=float) - np.asarray(center, dtype=float)) / safe_scale
