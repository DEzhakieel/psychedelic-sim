"""Attractor-landscape and chaos diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import STATE_SIZE, CognitiveDynamics


@dataclass(frozen=True)
class AttractorAnalysis:
    theta: np.ndarray
    lyapunov: float
    lyapunov_values: tuple[float, ...]
    n_attractors: int
    cluster_centers: np.ndarray
    cluster_sizes: np.ndarray
    cluster_tolerance: float
    max_norm: float
    regime: str

    def to_dict(self) -> dict:
        return {
            "theta": [float(value) for value in self.theta],
            "lyapunov": float(self.lyapunov),
            "lyapunov_values": [float(value) for value in self.lyapunov_values],
            "n_attractors": int(self.n_attractors),
            "cluster_centers": [
                [float(value) for value in center] for center in self.cluster_centers
            ],
            "cluster_sizes": [int(value) for value in self.cluster_sizes],
            "cluster_tolerance": float(self.cluster_tolerance),
            "max_norm": float(self.max_norm),
            "regime": self.regime,
        }


def cluster_states(
    states: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedily cluster nearby endpoint states.

    Chaotic trajectories usually produce one cluster per initial condition;
    stable fixed points collapse into one cluster, and multistable systems
    collapse into a few.
    """

    points = np.asarray(states, dtype=float)
    if points.ndim != 2 or points.shape[1] == 0:
        raise ValueError(f"states must have shape (n, dim), got {points.shape}")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    centers: list[np.ndarray] = []
    counts: list[int] = []
    for point in points:
        if not centers:
            centers.append(point.copy())
            counts.append(1)
            continue

        distances = np.linalg.norm(np.asarray(centers) - point, axis=1)
        index = int(np.argmin(distances))
        if distances[index] <= tolerance:
            counts[index] += 1
            centers[index] += (point - centers[index]) / counts[index]
        else:
            centers.append(point.copy())
            counts.append(1)

    if not centers:
        return np.empty((0, STATE_SIZE)), np.empty(0, dtype=int)

    centers_array = np.asarray(centers, dtype=float)
    counts_array = np.asarray(counts, dtype=int)

    # Merge centers that are closer together than the tolerance.
    while len(centers_array) > 1:
        distances = np.linalg.norm(
            centers_array[:, None, :] - centers_array[None, :, :], axis=-1
        )
        np.fill_diagonal(distances, np.inf)
        left, right = np.unravel_index(int(np.argmin(distances)), distances.shape)
        if distances[left, right] > tolerance:
            break
        total = counts_array[left] + counts_array[right]
        merged = (
            centers_array[left] * counts_array[left]
            + centers_array[right] * counts_array[right]
        ) / total
        keep = [i for i in range(len(centers_array)) if i not in {left, right}]
        centers_array = np.vstack([centers_array[keep], merged])
        counts_array = np.concatenate([counts_array[keep], [total]])

    # Refine assignments to the nearest center.
    for _ in range(30):
        distances = np.linalg.norm(
            points[:, None, :] - centers_array[None, :, :], axis=-1
        )
        labels = np.argmin(distances, axis=1)
        new_centers = []
        new_counts = []
        for index in range(len(centers_array)):
            members = points[labels == index]
            if len(members) == 0:
                continue
            new_centers.append(members.mean(axis=0))
            new_counts.append(len(members))
        new_centers_array = np.asarray(new_centers, dtype=float)
        new_counts_array = np.asarray(new_counts, dtype=int)
        if np.allclose(new_centers_array, centers_array):
            centers_array = new_centers_array
            counts_array = new_counts_array
            break
        centers_array = new_centers_array
        counts_array = new_counts_array

    order = np.argsort(-counts_array)
    return centers_array[order], counts_array[order]


def estimate_largest_lyapunov(
    dynamics: CognitiveDynamics,
    theta: np.ndarray,
    *,
    dt: float = 0.01,
    transient_steps: int = 4000,
    steps: int = 2500,
    seed: int = 0,
    initial_state: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Estimate the largest Lyapunov exponent with tangent-space QR steps.

    If the N axis is non-zero, passing an ``rng`` injects the same additive
    perturbation channel used by :meth:`CognitiveDynamics.integrate`.
    """

    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if transient_steps < 0:
        raise ValueError("transient_steps must be non-negative")

    if rng is None:
        rng = np.random.default_rng(seed)
    size = int(getattr(dynamics, "state_size", STATE_SIZE))
    state = (
        rng.normal(0.0, 0.1, size=size)
        if initial_state is None
        else np.asarray(initial_state, dtype=float).copy()
    )
    if state.shape != (size,):
        raise ValueError(f"initial_state must have shape {(size,)}")

    for _ in range(transient_steps):
        state = dynamics.rk4_step(state, theta, dt, rng=rng)

    tangent = rng.normal(size=size)
    tangent /= np.linalg.norm(tangent)

    total = 0.0
    completed = 0
    for _ in range(steps):
        state, tangent = dynamics.rk4_step_with_tangent(
            state, tangent, theta, dt, rng=rng
        )
        norm = float(np.linalg.norm(tangent))
        if not np.isfinite(norm) or norm == 0.0:
            break
        total += np.log(norm)
        tangent /= norm
        completed += 1

    if completed == 0:
        return float("-inf")
    return total / (completed * dt)


def analyze_attractors(
    dynamics: CognitiveDynamics,
    theta: np.ndarray,
    *,
    n_starts: int = 16,
    seed: int = 42,
    dt: float = 0.01,
    transient_steps: int = 6000,
    lyapunov_steps: int = 2500,
    lyapunov_starts: int = 3,
    cluster_tolerance: float = 0.4,
    chaos_threshold: float = 0.02,
    initial_states: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> AttractorAnalysis:
    """Run a multi-start experiment at fixed theta.

    The endpoint clustering estimates how many attracting states exist.
    Several tangent-space probes are used for the Lyapunov estimate so that
    coexisting chaotic and periodic attractors are less likely to be missed.

    When the N axis is non-zero, the supplied ``rng`` drives the additive
    perturbation channel for both endpoint integration and Lyapunov probes.
    """

    if n_starts < 2 and initial_states is None:
        raise ValueError("n_starts must be at least 2")
    if transient_steps < 0:
        raise ValueError("transient_steps must be non-negative")
    if lyapunov_steps <= 0:
        raise ValueError("lyapunov_steps must be positive")
    if lyapunov_starts < 1:
        raise ValueError("lyapunov_starts must be at least 1")

    if rng is None:
        rng = np.random.default_rng(seed)
    size = int(getattr(dynamics, "state_size", STATE_SIZE))
    if initial_states is None:
        initials = rng.normal(0.0, 1.0, size=(n_starts, size))
    else:
        initials = np.asarray(initial_states, dtype=float)
        if initials.ndim != 2 or initials.shape[1] != size:
            raise ValueError(
                f"initial_states must have shape (n, {size}), got {initials.shape}"
            )

    final_states = dynamics.integrate(
        initials,
        theta,
        dt=dt,
        steps=transient_steps,
        rng=rng,
    )
    centers, counts = cluster_states(final_states, cluster_tolerance)
    lyapunov_values = tuple(
        estimate_largest_lyapunov(
            dynamics,
            theta,
            dt=dt,
            transient_steps=transient_steps,
            steps=lyapunov_steps,
            seed=seed + 1 + 101 * probe,
            rng=rng,
        )
        for probe in range(lyapunov_starts)
    )
    lyapunov = max(lyapunov_values)

    if lyapunov > chaos_threshold:
        regime = "chaotic"
    elif len(centers) > 1:
        regime = "multistable"
    else:
        regime = "stable"

    return AttractorAnalysis(
        theta=np.asarray(theta, dtype=float).copy(),
        lyapunov=float(lyapunov),
        lyapunov_values=lyapunov_values,
        n_attractors=int(len(centers)),
        cluster_centers=centers,
        cluster_sizes=counts,
        cluster_tolerance=float(cluster_tolerance),
        max_norm=float(np.max(np.linalg.norm(final_states, axis=1))),
        regime=regime,
    )


def nearest_cluster(
    analysis: AttractorAnalysis,
    state: np.ndarray,
) -> tuple[int, float]:
    """Return the index and distance of the nearest attractor cluster."""

    state = np.asarray(state, dtype=float)
    if state.shape != (STATE_SIZE,):
        raise ValueError(f"state must have shape {(STATE_SIZE,)}, got {state.shape}")
    if analysis.n_attractors == 0:
        return -1, float("inf")
    distances = np.linalg.norm(analysis.cluster_centers - state, axis=1)
    index = int(np.argmin(distances))
    return index, float(distances[index])
