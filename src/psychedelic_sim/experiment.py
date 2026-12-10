"""The dynamical-systems experiment: sweep theta and classify regimes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .attractors import (
    AttractorAnalysis,
    analyze_attractors,
    nearest_cluster,
)
from .dynamics import STATE_SIZE, CognitiveDynamics
from .params import (
    PARAMETER_NAMES,
    PROCESS_COLUMNS,
    THETA_COLUMNS,
    ParameterTarget,
)
from .profiles import get_profile
from .schedule import ThetaSchedule, build_roundtrip_schedule


@dataclass(frozen=True)
class ExperimentConfig:
    duration: float = 240.0
    dt: float = 0.01
    seed: int = 42
    profile: str = "intense"
    start_profile: str = "baseline"
    target_params: tuple[float, ...] | None = None
    checkpoints: int = 8
    n_starts: int = 16
    transient_steps: int = 6000
    lyapunov_steps: int = 2500
    lyapunov_starts: int = 3
    cluster_tolerance: float = 0.4
    chaos_threshold: float = 0.02
    settle_alpha: float = 0.45
    record_every: int = 5
    bias_gain: float = 0.25

    def __post_init__(self) -> None:
        if self.duration <= 0.0:
            raise ValueError("duration must be positive")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.dt > self.duration:
            raise ValueError("dt cannot exceed duration")
        if self.n_steps > 500_000:
            raise ValueError("experiment would produce more than 500,000 steps")
        if self.checkpoints < 2:
            raise ValueError("checkpoints must be at least 2")
        if self.n_starts < 2:
            raise ValueError("n_starts must be at least 2")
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
        if not 0.0 <= self.settle_alpha <= 1.0:
            raise ValueError("settle_alpha must be in [0, 1]")
        if self.record_every < 1:
            raise ValueError("record_every must be at least 1")
        if self.bias_gain < 0.0:
            raise ValueError("bias_gain must be non-negative")
        if self.target_params is not None:
            if len(self.target_params) != len(PARAMETER_NAMES):
                raise ValueError(
                    f"target_params must contain {len(PARAMETER_NAMES)} values"
                )
            if any(not 0.0 <= value <= 1.0 for value in self.target_params):
                raise ValueError("target_params must all be in [0, 1]")

    @property
    def n_steps(self) -> int:
        return max(2, int(round(self.duration / self.dt)) + 1)


@dataclass(frozen=True)
class ExperimentResult:
    config: ExperimentConfig
    schedule: ThetaSchedule
    times: np.ndarray
    thetas: np.ndarray
    states: np.ndarray
    checkpoint_alphas: np.ndarray
    checkpoints: tuple[AttractorAnalysis, ...]
    transitions: tuple[dict, ...]
    settle: AttractorAnalysis
    control_state: np.ndarray
    final_state: np.ndarray
    control_cluster: int
    final_cluster: int
    passed_through_chaos: bool
    new_attractor: bool

    def phase_rows(self) -> list[dict]:
        rows = []
        for alpha, analysis in zip(self.checkpoint_alphas, self.checkpoints):
            row = {"alpha": float(alpha)}
            row.update(
                {
                    name: float(value)
                    for name, value in zip(PARAMETER_NAMES, analysis.theta)
                }
            )
            row["lyapunov"] = float(analysis.lyapunov)
            row["n_attractors"] = int(analysis.n_attractors)
            row["regime"] = analysis.regime
            rows.append(row)
        return rows

    def trajectory_rows(self) -> list[dict]:
        rows = []
        for i, t in enumerate(self.times):
            row = {"t": float(t)}
            row.update(
                {
                    column: float(value)
                    for column, value in zip(THETA_COLUMNS, self.thetas[i])
                }
            )
            row.update(
                {
                    column: float(value)
                    for column, value in zip(PROCESS_COLUMNS, self.states[i])
                }
            )
            rows.append(row)
        return rows

    def summary(self) -> dict:
        return {
            "config": {
                "duration": float(self.config.duration),
                "dt": float(self.config.dt),
                "seed": int(self.config.seed),
                "profile": self.config.profile,
                "start_profile": self.config.start_profile,
                "target_params": (
                    [float(value) for value in self.config.target_params]
                    if self.config.target_params is not None
                    else None
                ),
                "checkpoints": int(self.config.checkpoints),
                "n_starts": int(self.config.n_starts),
                "transient_steps": int(self.config.transient_steps),
                "lyapunov_steps": int(self.config.lyapunov_steps),
                "lyapunov_starts": int(self.config.lyapunov_starts),
                "cluster_tolerance": float(self.config.cluster_tolerance),
                "chaos_threshold": float(self.config.chaos_threshold),
                "settle_alpha": float(self.config.settle_alpha),
                "record_every": int(self.config.record_every),
                "bias_gain": float(self.config.bias_gain),
            },
            "start_parameters": {
                name: float(value)
                for name, value in zip(PARAMETER_NAMES, self.schedule.at(0.0))
            },
            "peak_parameters": {
                name: float(value)
                for name, value in zip(PARAMETER_NAMES, self.schedule.at(0.5))
            },
            "settle_parameters": {
                name: float(value)
                for name, value in zip(PARAMETER_NAMES, self.schedule.at(1.0))
            },
            "checkpoint_alphas": [float(value) for value in self.checkpoint_alphas],
            "phase_landscape": [
                analysis.to_dict() for analysis in self.checkpoints
            ],
            "transitions": list(self.transitions),
            "settle": {
                **self.settle.to_dict(),
                "control_state": [float(value) for value in self.control_state],
                "final_state": [float(value) for value in self.final_state],
                "control_cluster": int(self.control_cluster),
                "final_cluster": int(self.final_cluster),
                "passed_through_chaos": bool(self.passed_through_chaos),
                "new_attractor": bool(self.new_attractor),
            },
        }


def resolve_theta(config: ExperimentConfig) -> tuple[ParameterTarget, ParameterTarget]:
    start = get_profile(config.start_profile)
    if config.target_params is not None:
        target = ParameterTarget(
            **{
                name: float(value)
                for name, value in zip(PARAMETER_NAMES, config.target_params)
            }
        )
    else:
        target = get_profile(config.profile)
    return start, target


def _transition_records(
    alphas: np.ndarray,
    analyses: tuple[AttractorAnalysis, ...],
) -> tuple[dict, ...]:
    records = []
    e_index = PARAMETER_NAMES.index("E")
    for i in range(1, len(analyses)):
        previous = analyses[i - 1]
        current = analyses[i]
        if previous.regime == current.regime:
            continue
        alpha = 0.5 * (float(alphas[i - 1]) + float(alphas[i]))
        records.append(
            {
                "from_regime": previous.regime,
                "to_regime": current.regime,
                "from_alpha": float(alphas[i - 1]),
                "to_alpha": float(alphas[i]),
                "alpha": alpha,
                "E": float(0.5 * (previous.theta[e_index] + current.theta[e_index])),
                "lyapunov_before": float(previous.lyapunov),
                "lyapunov_after": float(current.lyapunov),
            }
        )
    return tuple(records)


def run_experiment(config: ExperimentConfig = ExperimentConfig()) -> ExperimentResult:
    """Run the theta sweep and return the phase-transition analysis."""

    start, target = resolve_theta(config)
    schedule = build_roundtrip_schedule(
        start,
        target,
        settle_alpha=config.settle_alpha,
    )
    dynamics = CognitiveDynamics(bias_gain=config.bias_gain)

    start_theta = start.as_array()
    target_theta = target.as_array()
    alphas = np.linspace(0.0, 1.0, config.checkpoints)
    checkpoints = []
    for i, alpha in enumerate(alphas):
        theta = start_theta + float(alpha) * (target_theta - start_theta)
        checkpoints.append(
            analyze_attractors(
                dynamics,
                theta,
                n_starts=config.n_starts,
                seed=config.seed + 1000 * i,
                dt=config.dt,
                transient_steps=config.transient_steps,
                lyapunov_steps=config.lyapunov_steps,
                lyapunov_starts=config.lyapunov_starts,
                cluster_tolerance=config.cluster_tolerance,
                chaos_threshold=config.chaos_threshold,
            )
        )
    checkpoints_tuple = tuple(checkpoints)
    transitions = _transition_records(alphas, checkpoints_tuple)

    n_steps = config.n_steps
    all_times = np.linspace(0.0, config.duration, n_steps)
    recorded_times: list[float] = []
    recorded_thetas: list[np.ndarray] = []
    recorded_states: list[np.ndarray] = []
    state = np.zeros(STATE_SIZE, dtype=float)
    trajectory_rng = np.random.default_rng(config.seed)

    for i, t in enumerate(all_times):
        theta = schedule.at_time(float(t), config.duration)
        if i % config.record_every == 0 or i == n_steps - 1:
            recorded_times.append(float(t))
            recorded_thetas.append(theta.copy())
            recorded_states.append(state.copy())
        if i < n_steps - 1:
            state = dynamics.rk4_step(
                state, theta, config.dt, rng=trajectory_rng
            )

    final_state = state.copy()
    settle_theta = schedule.at(1.0)
    settle = analyze_attractors(
        dynamics,
        settle_theta,
        n_starts=config.n_starts,
        seed=config.seed + 500_000,
        dt=config.dt,
        transient_steps=config.transient_steps,
        lyapunov_steps=config.lyapunov_steps,
        lyapunov_starts=config.lyapunov_starts,
        cluster_tolerance=config.cluster_tolerance,
        chaos_threshold=config.chaos_threshold,
    )
    control_state = dynamics.integrate(
        np.zeros(STATE_SIZE, dtype=float),
        settle_theta,
        dt=config.dt,
        steps=config.transient_steps,
        rng=np.random.default_rng(config.seed + 750_000),
    )
    control_cluster, _ = nearest_cluster(settle, control_state)
    final_cluster, _ = nearest_cluster(settle, final_state)
    passed_through_chaos = any(
        analysis.regime == "chaotic" for analysis in checkpoints_tuple
    )
    new_attractor = (
        passed_through_chaos
        and settle.regime != "chaotic"
        and control_cluster >= 0
        and final_cluster >= 0
        and control_cluster != final_cluster
    )

    return ExperimentResult(
        config=config,
        schedule=schedule,
        times=np.asarray(recorded_times, dtype=float),
        thetas=np.asarray(recorded_thetas, dtype=float),
        states=np.asarray(recorded_states, dtype=float),
        checkpoint_alphas=alphas,
        checkpoints=checkpoints_tuple,
        transitions=transitions,
        settle=settle,
        control_state=control_state,
        final_state=final_state,
        control_cluster=control_cluster,
        final_cluster=final_cluster,
        passed_through_chaos=passed_through_chaos,
        new_attractor=new_attractor,
    )
