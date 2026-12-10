"""System identification for the discrete-time cognitive map.

The hand-configured simulator is treated as a data-generating process. We
collect transitions

    (x_t, theta_t) -> x_{t+1}

and fit a polynomial map

    x_{t+1} ~= Phi(x_t, theta_t) @ W

with ridge regression. The fitted map implements the same small interface as
:class:`psychedelic_sim.dynamics.CognitiveDynamics`, so it can be passed to the
existing attractor and Lyapunov diagnostics.

This is classical linear-in-parameters system identification, not neural
network training.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np

from .dynamics import STATE_SIZE, CognitiveDynamics
from .params import PARAMETER_NAMES, PARAMETER_SIZE

N_INDEX = PARAMETER_NAMES.index("N")
T_INDEX = PARAMETER_NAMES.index("T")


def polynomial_exponents(n_features: int, degree: int) -> np.ndarray:
    """Return exponent rows for all monomials up to ``degree``."""

    if n_features < 1:
        raise ValueError("n_features must be positive")
    if degree < 0:
        raise ValueError("degree must be non-negative")

    rows: list[np.ndarray] = []
    for total_degree in range(degree + 1):
        for combination in combinations_with_replacement(range(n_features), total_degree):
            exponents = np.zeros(n_features, dtype=np.int8)
            for index in combination:
                exponents[index] += 1
            rows.append(exponents)
    return np.asarray(rows, dtype=np.int8)


class PolynomialFeatures:
    """Full polynomial expansion of a batch of vectors."""

    def __init__(self, degree: int = 2) -> None:
        if degree < 1:
            raise ValueError("degree must be at least 1")
        self.degree = int(degree)
        self.exponents_: np.ndarray | None = None
        self.n_input_features_: int | None = None
        self._pair_i: np.ndarray | None = None
        self._pair_j: np.ndarray | None = None
        self._triple_i: np.ndarray | None = None
        self._triple_j: np.ndarray | None = None
        self._triple_k: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> PolynomialFeatures:
        array = np.asarray(values, dtype=float)
        if array.ndim != 2:
            raise ValueError("values must be a 2D array")
        self.n_input_features_ = int(array.shape[1])
        self.exponents_ = polynomial_exponents(self.n_input_features_, self.degree)
        if self.degree >= 2:
            pairs = [
                (i, j)
                for i in range(self.n_input_features_)
                for j in range(i, self.n_input_features_)
            ]
            self._pair_i = np.asarray([pair[0] for pair in pairs], dtype=int)
            self._pair_j = np.asarray([pair[1] for pair in pairs], dtype=int)
        if self.degree == 3:
            triples = [
                (i, j, k)
                for i in range(self.n_input_features_)
                for j in range(i, self.n_input_features_)
                for k in range(j, self.n_input_features_)
            ]
            self._triple_i = np.asarray([triple[0] for triple in triples], dtype=int)
            self._triple_j = np.asarray([triple[1] for triple in triples], dtype=int)
            self._triple_k = np.asarray([triple[2] for triple in triples], dtype=int)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.exponents_ is None or self.n_input_features_ is None:
            raise RuntimeError("PolynomialFeatures must be fitted first")
        array = np.asarray(values, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_input_features_:
            raise ValueError(
                f"expected shape (n, {self.n_input_features_}), got {array.shape}"
            )

        n_samples = array.shape[0]
        n_features = self.n_input_features_
        if self.degree == 1:
            return np.concatenate(
                [np.ones((n_samples, 1), dtype=float), array], axis=1
            )
        if self.degree == 2:
            quadratic = array[:, self._pair_i] * array[:, self._pair_j]
            return np.concatenate(
                [np.ones((n_samples, 1), dtype=float), array, quadratic], axis=1
            )
        if self.degree == 3:
            return self._transform_cubic(array)

        with np.errstate(over="ignore", invalid="ignore"):
            powers = [
                array[:, column][:, None] ** np.arange(self.degree + 1)
                for column in range(n_features)
            ]
            output = np.empty((n_samples, len(self.exponents_)), dtype=float)
            for term, exponents in enumerate(self.exponents_):
                value = np.ones(n_samples, dtype=float)
                for column, exponent in enumerate(exponents):
                    if exponent:
                        value *= powers[column][:, exponent]
                output[:, term] = value
        return output

    def _transform_cubic(self, array: np.ndarray) -> np.ndarray:
        n_samples = array.shape[0]
        output = np.empty(
            (n_samples, 1 + self.n_input_features_ + len(self._pair_i) + len(self._triple_i)),
            dtype=float,
        )
        output[:, 0] = 1.0
        linear_end = 1 + self.n_input_features_
        output[:, 1:linear_end] = array
        quadratic_end = linear_end + len(self._pair_i)
        chunk = 4096
        with np.errstate(over="ignore", invalid="ignore"):
            for start in range(0, n_samples, chunk):
                end = min(start + chunk, n_samples)
                block = array[start:end]
                output[start:end, linear_end:quadratic_end] = (
                    block[:, self._pair_i] * block[:, self._pair_j]
                )
                output[start:end, quadratic_end:] = (
                    block[:, self._triple_i]
                    * block[:, self._triple_j]
                    * block[:, self._triple_k]
                )
        return output

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        return self.fit(values).transform(values)


@dataclass(frozen=True)
class TransitionData:
    """Aligned one-step transitions from the data-generating process."""

    x: np.ndarray
    theta: np.ndarray
    x_next: np.ndarray
    trajectory_id: np.ndarray
    dt: float

    def __post_init__(self) -> None:
        n = len(self.x)
        if self.x.shape != (n, STATE_SIZE):
            raise ValueError(f"x must have shape (n, {STATE_SIZE})")
        if self.theta.shape != (n, PARAMETER_SIZE):
            raise ValueError(f"theta must have shape (n, {PARAMETER_SIZE})")
        if self.x_next.shape != (n, STATE_SIZE):
            raise ValueError(f"x_next must have shape (n, {STATE_SIZE})")
        if self.trajectory_id.shape != (n,):
            raise ValueError("trajectory_id must have shape (n,)")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def subset(self, indices: np.ndarray) -> TransitionData:
        return TransitionData(
            x=self.x[indices],
            theta=self.theta[indices],
            x_next=self.x_next[indices],
            trajectory_id=self.trajectory_id[indices],
            dt=self.dt,
        )


def collect_transitions(
    dynamics: CognitiveDynamics,
    *,
    n_trajectories: int = 200,
    steps: int = 50,
    dt: float = 0.01,
    seed: int = 0,
    theta_low: float = 0.05,
    theta_high: float = 0.95,
    initial_scale: float = 1.0,
    theta_change_every: int | None = None,
    noise_std: float = 0.0,
    max_state_norm: float = 50.0,
    rng: np.random.Generator | None = None,
) -> TransitionData:
    """Generate transitions from the simulator for system identification.

    The ``N`` axis is held at zero and no stochastic increment is passed to the
    integrator: here we identify the deterministic map ``F`` and treat
    ``epsilon_t`` as a separate observation-noise term.
    """

    if n_trajectories < 1:
        raise ValueError("n_trajectories must be positive")
    if steps < 1:
        raise ValueError("steps must be positive")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if not 0.0 <= theta_low < theta_high <= 1.0:
        raise ValueError("theta bounds must satisfy 0 <= low < high <= 1")
    if initial_scale <= 0.0:
        raise ValueError("initial_scale must be positive")
    if theta_change_every is not None and theta_change_every < 1:
        raise ValueError("theta_change_every must be positive or None")
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative")
    if max_state_norm <= 0.0:
        raise ValueError("max_state_norm must be positive")

    sampler = np.random.default_rng(seed) if rng is None else rng
    xs: list[np.ndarray] = []
    thetas: list[np.ndarray] = []
    nexts: list[np.ndarray] = []
    ids: list[int] = []

    for trajectory in range(n_trajectories):
        state = sampler.normal(0.0, initial_scale, size=STATE_SIZE)
        theta = sampler.uniform(theta_low, theta_high, size=PARAMETER_SIZE)
        theta[N_INDEX] = 0.0

        for step in range(steps):
            if (
                theta_change_every is not None
                and step > 0
                and step % theta_change_every == 0
            ):
                theta = sampler.uniform(theta_low, theta_high, size=PARAMETER_SIZE)
                theta[N_INDEX] = 0.0

            next_state = dynamics.rk4_step(state, theta, dt, rng=None)
            if not np.all(np.isfinite(next_state)):
                break
            if float(np.max(np.abs(next_state))) > max_state_norm:
                break

            observed_next = next_state
            if noise_std > 0.0:
                observed_next = next_state + noise_std * sampler.standard_normal(
                    STATE_SIZE
                )

            xs.append(state.copy())
            thetas.append(theta.copy())
            nexts.append(observed_next.copy())
            ids.append(trajectory)
            state = next_state

    if not xs:
        raise RuntimeError("no finite transitions were generated")

    return TransitionData(
        x=np.asarray(xs, dtype=float),
        theta=np.asarray(thetas, dtype=float),
        x_next=np.asarray(nexts, dtype=float),
        trajectory_id=np.asarray(ids, dtype=int),
        dt=float(dt),
    )


def split_by_trajectory(
    data: TransitionData,
    *,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[TransitionData, TransitionData]:
    """Split transitions without leaking steps from the same trajectory."""

    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    identifiers = np.unique(data.trajectory_id)
    if len(identifiers) < 2:
        raise ValueError("at least two trajectories are needed for a split")

    rng = np.random.default_rng(seed)
    shuffled = identifiers.copy()
    rng.shuffle(shuffled)
    n_test = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * test_fraction))))
    test_ids = set(int(value) for value in shuffled[:n_test])
    test_mask = np.asarray(
        [int(value) in test_ids for value in data.trajectory_id], dtype=bool
    )
    return data.subset(~test_mask), data.subset(test_mask)


class PolynomialMap:
    """A ridge-regularized polynomial estimate of ``(x, theta) -> x'``."""

    def __init__(
        self,
        *,
        degree: int = 2,
        ridge: float = 1e-3,
        include_inverse_time: bool = True,
        fit_increment: bool = True,
    ) -> None:
        if degree < 1:
            raise ValueError("degree must be at least 1")
        if ridge < 0.0:
            raise ValueError("ridge must be non-negative")
        self.degree = int(degree)
        self.ridge = float(ridge)
        self.include_inverse_time = bool(include_inverse_time)
        self.fit_increment = bool(fit_increment)
        self.features_: PolynomialFeatures | None = None
        self.coefficients_: np.ndarray | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_scale_: np.ndarray | None = None
        self.dt_: float | None = None

    def _design(self, x: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, bool]:
        x_array = np.asarray(x, dtype=float)
        theta_array = np.asarray(theta, dtype=float)
        single = x_array.ndim == 1 and theta_array.ndim == 1

        if x_array.ndim == 1:
            x_array = x_array[None, :]
        if theta_array.ndim == 1:
            theta_array = theta_array[None, :]
        if x_array.ndim != 2 or theta_array.ndim != 2:
            raise ValueError("x and theta must be 1D or 2D arrays")
        if x_array.shape[1] != STATE_SIZE:
            raise ValueError(f"x must have {STATE_SIZE} columns")
        if theta_array.shape[1] != PARAMETER_SIZE:
            raise ValueError(f"theta must have {PARAMETER_SIZE} columns")

        if x_array.shape[0] == 1 and theta_array.shape[0] > 1:
            x_array = np.repeat(x_array, theta_array.shape[0], axis=0)
        elif theta_array.shape[0] == 1 and x_array.shape[0] > 1:
            theta_array = np.repeat(theta_array, x_array.shape[0], axis=0)
        if x_array.shape[0] != theta_array.shape[0]:
            raise ValueError("x and theta batch sizes do not match")

        design = np.concatenate([x_array, theta_array], axis=1)
        if self.include_inverse_time:
            inverse_time = 1.0 / np.maximum(0.5 + theta_array[:, T_INDEX], 0.05)
            design = np.concatenate([design, inverse_time[:, None]], axis=1)
        return design, single

    def fit(self, data: TransitionData) -> PolynomialMap:
        if len(data) < 1:
            raise ValueError("cannot fit an empty dataset")
        design, _ = self._design(data.x, data.theta)
        self.features_ = PolynomialFeatures(self.degree).fit(design)
        features = self.features_.transform(design)

        self.feature_mean_ = features.mean(axis=0)
        self.feature_scale_ = features.std(axis=0)
        constant = self.feature_scale_ < 1e-12
        self.feature_scale_[constant] = 1.0
        self.feature_mean_[constant] = 0.0
        features = (features - self.feature_mean_) / self.feature_scale_

        gram = features.T @ features
        if self.fit_increment:
            rhs = features.T @ (data.x_next - data.x)
        else:
            rhs = features.T @ data.x_next
        gram.flat[:: gram.shape[0] + 1] += self.ridge
        self.coefficients_ = np.linalg.solve(gram, rhs)
        self.dt_ = float(data.dt)
        return self

    def predict(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        if self.coefficients_ is None or self.features_ is None:
            raise RuntimeError("PolynomialMap must be fitted first")
        design, single = self._design(x, theta)
        features = self.features_.transform(design)
        features = (features - self.feature_mean_) / self.feature_scale_
        with np.errstate(over="ignore", invalid="ignore"):
            prediction = features @ self.coefficients_
        if self.fit_increment:
            prediction = prediction + design[:, :STATE_SIZE]
        return prediction[0] if single else prediction

    def score(self, data: TransitionData) -> float:
        prediction = self.predict(data.x, data.theta)
        return float(np.sqrt(np.mean((prediction - data.x_next) ** 2)))

    def r2(self, data: TransitionData) -> float:
        prediction = self.predict(data.x, data.theta)
        residual = float(np.sum((prediction - data.x_next) ** 2))
        total = float(np.sum((data.x_next - data.x_next.mean(axis=0)) ** 2))
        return 1.0 - residual / total if total > 0.0 else 1.0

    def increment_score(self, data: TransitionData) -> float:
        prediction = self.predict(data.x, data.theta) - data.x
        target = data.x_next - data.x
        return float(np.sqrt(np.mean((prediction - target) ** 2)))

    def increment_r2(self, data: TransitionData) -> float:
        prediction = self.predict(data.x, data.theta) - data.x
        target = data.x_next - data.x
        residual = float(np.sum((prediction - target) ** 2))
        total = float(np.sum((target - target.mean(axis=0)) ** 2))
        return 1.0 - residual / total if total > 0.0 else 1.0

    def jacobian(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Finite-difference Jacobian of the estimated map with respect to x."""

        state = np.asarray(x, dtype=float)
        if state.shape != (STATE_SIZE,):
            raise ValueError(f"x must have shape {(STATE_SIZE,)}")
        epsilon = 1e-6
        probe = np.repeat(state[None, :], STATE_SIZE + 1, axis=0)
        probe[1:, :] += epsilon * np.eye(STATE_SIZE)
        predictions = self.predict(probe, np.asarray(theta, dtype=float))
        return (predictions[1:] - predictions[0]).T / epsilon

    # The attractor diagnostics expect the same small interface as the
    # continuous-time dynamics. The estimated map is already one discrete step.
    def rk4_step(
        self,
        x: np.ndarray,
        theta: np.ndarray,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del rng
        self._check_dt(dt)
        return self.predict(x, theta)

    def _check_dt(self, dt: float) -> None:
        if self.dt_ is not None and abs(float(dt) - self.dt_) > 1e-12:
            raise ValueError(
                "the estimated map is one discrete step fitted at "
                f"dt={self.dt_:g}; got dt={float(dt):g}"
            )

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

    def rk4_step_with_tangent(
        self,
        x: np.ndarray,
        tangent: np.ndarray,
        theta: np.ndarray,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del rng
        self._check_dt(dt)
        state = np.asarray(x, dtype=float)
        vector = np.asarray(tangent, dtype=float)
        if state.shape != (STATE_SIZE,) or vector.shape != (STATE_SIZE,):
            raise ValueError(f"x and tangent must have shape {(STATE_SIZE,)}")
        return self.predict(state, theta), self.jacobian(state, theta) @ vector


def rollout_rmse(
    model: PolynomialMap,
    data: TransitionData,
    *,
    max_steps: int = 20,
) -> float:
    """Free-running rollout error on held-out trajectories."""

    errors: list[np.ndarray] = []
    for identifier in np.unique(data.trajectory_id):
        mask = data.trajectory_id == identifier
        states = data.x[mask]
        thetas = data.theta[mask]
        targets = data.x_next[mask]
        state = states[0].copy()
        for step in range(min(len(states), max_steps)):
            state = model.predict(state, thetas[step])
            errors.append(state - targets[step])
            if not np.all(np.isfinite(state)):
                break
    if not errors:
        return float("inf")
    stacked = np.asarray(errors, dtype=float)
    if not np.all(np.isfinite(stacked)):
        return float("inf")
    return float(np.sqrt(np.mean(stacked**2)))


@dataclass(frozen=True)
class SysIDReport:
    degree: int
    n_features: int
    train_size: int
    test_size: int
    one_step_rmse: float
    one_step_r2: float
    increment_r2: float
    rollout_rmse: float

    def format(self) -> str:
        return "\n".join(
            [
                "System identification",
                "=" * 62,
                f"map degree        : {self.degree}",
                f"features          : {self.n_features}",
                f"train transitions : {self.train_size}",
                f"test transitions  : {self.test_size}",
                f"one-step RMSE     : {self.one_step_rmse:.6f}",
                f"one-step R^2      : {self.one_step_r2:.6f}",
                f"increment R^2     : {self.increment_r2:.6f}",
                f"rollout RMSE      : {self.rollout_rmse:.6f}",
            ]
        )


def fit_sysid(
    train: TransitionData,
    test: TransitionData,
    *,
    degree: int = 3,
    ridge: float = 1e-3,
    include_inverse_time: bool = True,
    rollout_steps: int = 20,
) -> tuple[PolynomialMap, SysIDReport]:
    """Fit the map and return a compact held-out performance report."""

    model = PolynomialMap(
        degree=degree,
        ridge=ridge,
        include_inverse_time=include_inverse_time,
    ).fit(train)
    report = SysIDReport(
        degree=degree,
        n_features=int(len(model.features_.exponents_)),
        train_size=len(train),
        test_size=len(test),
        one_step_rmse=model.score(test),
        one_step_r2=model.r2(test),
        increment_r2=model.increment_r2(test),
        rollout_rmse=rollout_rmse(model, test, max_steps=rollout_steps),
    )
    return model, report


@dataclass(frozen=True)
class SysIDConfig:
    """Data-collection and fitting settings for simulator identification."""

    n_trajectories: int = 200
    steps: int = 100
    dt: float = 0.01
    seed: int = 0
    theta_low: float = 0.05
    theta_high: float = 0.95
    initial_scale: float = 1.0
    theta_change_every: int | None = 10
    degree: int = 3
    ridge: float = 1e-3
    test_fraction: float = 0.2
    rollout_steps: int = 20

    def __post_init__(self) -> None:
        if self.n_trajectories < 2:
            raise ValueError("n_trajectories must be at least 2")
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if not 0.0 <= self.theta_low < self.theta_high <= 1.0:
            raise ValueError("theta bounds must satisfy 0 <= low < high <= 1")
        if self.initial_scale <= 0.0:
            raise ValueError("initial_scale must be positive")
        if self.theta_change_every is not None and self.theta_change_every < 1:
            raise ValueError("theta_change_every must be positive or None")
        if self.degree < 1:
            raise ValueError("degree must be at least 1")
        if self.ridge < 0.0:
            raise ValueError("ridge must be non-negative")
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must be in (0, 1)")
        if self.rollout_steps < 1:
            raise ValueError("rollout_steps must be positive")


@dataclass(frozen=True)
class SysIDResult:
    model: PolynomialMap
    report: SysIDReport
    config: SysIDConfig

    def format(self) -> str:
        return "\n".join(
            [
                self.report.format(),
                f"data trajectories : {self.config.n_trajectories}",
                f"steps/trajectory : {self.config.steps}",
                f"theta resample   : {self.config.theta_change_every}",
                f"dt               : {self.config.dt:g}",
                f"data seed        : {self.config.seed}",
            ]
        )


def identify_dynamics(
    config: SysIDConfig = SysIDConfig(),
    *,
    dynamics: CognitiveDynamics | None = None,
) -> SysIDResult:
    """Collect transitions from the simulator and fit the polynomial map."""

    source = CognitiveDynamics() if dynamics is None else dynamics
    data = collect_transitions(
        source,
        n_trajectories=config.n_trajectories,
        steps=config.steps,
        dt=config.dt,
        seed=config.seed,
        theta_low=config.theta_low,
        theta_high=config.theta_high,
        initial_scale=config.initial_scale,
        theta_change_every=config.theta_change_every,
    )
    train, test = split_by_trajectory(
        data,
        test_fraction=config.test_fraction,
        seed=config.seed + 1,
    )
    model, report = fit_sysid(
        train,
        test,
        degree=config.degree,
        ridge=config.ridge,
        rollout_steps=config.rollout_steps,
    )
    return SysIDResult(model=model, report=report, config=config)
