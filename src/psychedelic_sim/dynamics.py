"""Continuous-time cognitive dynamics with ten latent control axes.

The state is an 8-dimensional vector of cognitive processes:

    x = [S, PE, SM, AT, AF, RF, EN, GI]

The ten controls are:

    theta = [P, E, R, C, A, S, G, M, T, N]

The vector field is a Lorenz-96-inspired ring with parameter-dependent
forcing, damping, recurrence, cross-module coupling, attention gain,
self-model stabilization, sensory grounding, memory persistence, temporal
integration, and stochastic perturbation.
"""

from __future__ import annotations

import numpy as np

from .coupling import COUPLING_MATRIX
from .params import PARAMETER_SIZE, PROCESS_SIZE

STATE_SIZE = PROCESS_SIZE
THETA_SIZE = PARAMETER_SIZE


class CognitiveDynamics:
    """A small continuous-time dynamical system for the cognitive state."""

    def __init__(
        self,
        *,
        bias_gain: float = 0.25,
        forcing_offset: float = 0.8,
        forcing_span: float = 10.0,
        forcing_center: float = 0.5,
        advection_offset: float = 0.8,
        advection_gain: float = 0.4,
        recurrence_gain: float = 0.5,
        coupling_gain: float = 0.5,
        self_gain: float = 0.8,
        grounding_gain: float = 0.6,
        noise_gain: float = 0.35,
        coupling_mask: np.ndarray | None = None,
    ) -> None:
        for name, value in {
            "bias_gain": bias_gain,
            "forcing_offset": forcing_offset,
            "forcing_span": forcing_span,
            "forcing_center": forcing_center,
            "advection_offset": advection_offset,
            "advection_gain": advection_gain,
            "recurrence_gain": recurrence_gain,
            "coupling_gain": coupling_gain,
            "self_gain": self_gain,
            "grounding_gain": grounding_gain,
            "noise_gain": noise_gain,
        }.items():
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
        self.bias_gain = float(bias_gain)
        self.forcing_offset = float(forcing_offset)
        self.forcing_span = float(forcing_span)
        self.forcing_center = float(forcing_center)
        self.advection_offset = float(advection_offset)
        self.advection_gain = float(advection_gain)
        self.recurrence_gain = float(recurrence_gain)
        self.coupling_gain = float(coupling_gain)
        self.self_gain = float(self_gain)
        self.grounding_gain = float(grounding_gain)
        self.noise_gain = float(noise_gain)
        self.coupling_mask = self._validate_mask(coupling_mask)

    state_size = STATE_SIZE

    @staticmethod
    def _validate_mask(mask: np.ndarray | None) -> np.ndarray | None:
        if mask is None:
            return None
        values = np.asarray(mask, dtype=float)
        if values.shape != (STATE_SIZE,):
            raise ValueError(
                f"coupling_mask must have shape {(STATE_SIZE,)}, got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("coupling_mask must be finite")
        if np.any(values < 0.0):
            raise ValueError("coupling_mask entries must be non-negative")
        return values.copy()

    def _validate_theta(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (THETA_SIZE,):
            raise ValueError(f"theta must have shape {(THETA_SIZE,)}, got {theta.shape}")
        if np.any(theta < -1e-9) or np.any(theta > 1.0 + 1e-9):
            raise ValueError("theta values must be in [0, 1]")
        return np.clip(theta, 0.0, 1.0)

    def coefficients(self, theta: np.ndarray) -> dict[str, float | np.ndarray]:
        """Resolve theta into the coefficients of the vector field."""

        theta = self._validate_theta(theta)
        P, E, R, C, A, S, G, M, T, N = theta

        return {
            "advection": self.advection_offset + self.advection_gain * A,
            "damping": (0.5 + P) * (1.2 - 0.6 * M),
            "forcing": self.forcing_offset + self.forcing_span * (E - self.forcing_center),
            "recurrence": self.recurrence_gain * (R - 0.5),
            "coupling": self.coupling_gain * (C - 0.5),
            "self_stability": self.self_gain * (S - 0.5),
            "grounding": self.grounding_gain * (G - 0.5),
            "time_scale": max(0.5 + T, 0.05),
            "noise": self.noise_gain * N,
            "bias": self.bias_gain * (COUPLING_MATRIX @ (2.0 * theta - 1.0)),
        }

    def forcing(self, theta: np.ndarray) -> float:
        return float(self.coefficients(theta)["forcing"])

    def noise_scale(self, theta: np.ndarray) -> float:
        return float(self.coefficients(theta)["noise"])

    def vector_field(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Evaluate ``dx/dt`` for one state or a batch of states."""

        state = np.asarray(x, dtype=float)
        if state.shape[-1] != STATE_SIZE:
            raise ValueError(
                f"state must have last dimension {STATE_SIZE}, got shape {state.shape}"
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
        bias = np.asarray(coeffs["bias"], dtype=float)

        x_next = np.roll(state, -1, axis=-1)
        x_prev = np.roll(state, 1, axis=-1)
        x_prev2 = np.roll(state, 2, axis=-1)

        advection = (x_next - x_prev2) * x_prev
        feedback = x_prev - state
        diffusion = x_next + x_prev2 - 2.0 * state
        if self.coupling_mask is not None:
            diffusion = diffusion * self.coupling_mask

        # Self-model stability damps or excites the SM component (index 2).
        self_term = np.zeros_like(state)
        self_term[..., 2] = -s * state[..., 2]

        # Grounding pulls transmodal processes toward the current sensory
        # level. Low G instead pushes them away (internally generated world).
        sensory = 0.5 * (state[..., 0] + state[..., 1])
        ground = np.zeros_like(state)
        ground[..., 2:] = np.expand_dims(sensory, -1) - state[..., 2:]

        return (
            a * advection
            - p * state
            + r * feedback
            + c * diffusion
            + f
            + bias
            + self_term
            + g * ground
        ) / t

    def jacobian(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Analytic Jacobian for a single state vector."""

        state = np.asarray(x, dtype=float)
        if state.shape != (STATE_SIZE,):
            raise ValueError(
                f"state must have shape {(STATE_SIZE,)}, got {state.shape}"
            )
        coeffs = self.coefficients(theta)
        a = float(coeffs["advection"])
        p = float(coeffs["damping"])
        r = float(coeffs["recurrence"])
        c = float(coeffs["coupling"])
        s = float(coeffs["self_stability"])
        g = float(coeffs["grounding"])
        t = float(coeffs["time_scale"])

        jac = np.zeros((STATE_SIZE, STATE_SIZE), dtype=float)
        for i in range(STATE_SIZE):
            prev = (i - 1) % STATE_SIZE
            next_ = (i + 1) % STATE_SIZE
            prev2 = (i - 2) % STATE_SIZE
            weight = 1.0 if self.coupling_mask is None else float(self.coupling_mask[i])

            jac[i, i] += -p - r - 2.0 * c * weight
            jac[i, prev] += r + a * (state[next_] - state[prev2])
            jac[i, next_] += c * weight + a * state[prev]
            jac[i, prev2] += c * weight - a * state[prev]

        # Self-model stabilization acts on the SM component.
        jac[2, 2] += -s

        # Grounding depends on the mean of the two sensory processes.
        for i in range(2, STATE_SIZE):
            jac[i, 0] += 0.5 * g
            jac[i, 1] += 0.5 * g
            jac[i, i] += -g

        return jac / t

    def _stochastic_increment(
        self,
        theta: np.ndarray,
        dt: float,
        rng: np.random.Generator | None,
        shape: tuple[int, ...],
    ) -> np.ndarray | float:
        scale = self.noise_scale(theta)
        if scale == 0.0 or rng is None:
            return 0.0
        return scale * np.sqrt(dt) * rng.standard_normal(shape)

    def rk4_step(
        self,
        x: np.ndarray,
        theta: np.ndarray,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """One classical Runge-Kutta 4 step, vectorized over a batch.

        Additive perturbation is applied after the deterministic step when
        ``rng`` is provided and the N axis is non-zero.
        """

        if dt <= 0.0:
            raise ValueError("dt must be positive")
        state = np.asarray(x, dtype=float)
        k1 = self.vector_field(state, theta)
        k2 = self.vector_field(state + 0.5 * dt * k1, theta)
        k3 = self.vector_field(state + 0.5 * dt * k2, theta)
        k4 = self.vector_field(state + dt * k3, theta)
        stepped = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if rng is not None and self.noise_scale(theta) > 0.0:
            stepped = stepped + self._stochastic_increment(theta, dt, rng, stepped.shape)
        return stepped

    def rk4_step_with_tangent(
        self,
        x: np.ndarray,
        tangent: np.ndarray,
        theta: np.ndarray,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """RK4 step for a state and its tangent vector."""

        if dt <= 0.0:
            raise ValueError("dt must be positive")
        state = np.asarray(x, dtype=float)
        q = np.asarray(tangent, dtype=float)
        if state.shape != (STATE_SIZE,) or q.shape != (STATE_SIZE,):
            raise ValueError("state and tangent must both have shape (8,)")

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
        if rng is not None and self.noise_scale(theta) > 0.0:
            new_state = new_state + self._stochastic_increment(
                theta, dt, rng, new_state.shape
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
        """Integrate a single state or batch for a fixed number of steps."""

        if steps < 0:
            raise ValueError("steps must be non-negative")
        state = np.array(x0, dtype=float, copy=True)
        for _ in range(steps):
            state = self.rk4_step(state, theta, dt, rng=rng)
        return state
