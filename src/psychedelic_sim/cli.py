"""Command-line interface for the dynamical-systems experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .brain import format_brain, run_brain
from .bifurcation import (
    OBSERVABLES,
    BifurcationConfig,
    format_bifurcation,
    plot_bifurcation,
    run_bifurcation,
)
from .causal import (
    CausalConfig,
    format_causal,
    plot_causal,
    run_causal,
)
from .experiment import ExperimentConfig, run_experiment
from .fitting import (
    FitConfig,
    empirical_effects_from_rows,
    fit_profiles,
    format_fit,
    load_feature_rows,
    plot_fit,
    write_fit_json,
)
from .koopman import (
    KoopmanConfig,
    format_koopman,
    plot_koopman,
    run_koopman,
)
from .information import (
    InformationConfig,
    format_information,
    plot_information,
    run_information,
)
from .literature import format_literature
from .mechanism import (
    MechanismConfig,
    RingDynamics,
    association,
    critical_coupling,
    differentiation,
    format_mechanism,
    plot_mechanism,
    run_mechanism,
    scan_association,
)
from .params import PARAMETER_NAMES
from .profiles import PROFILES, format_phenomenology, get_profile
from .recovery import (
    RecoveryConfig,
    format_recovery,
    plot_recovery,
    run_recovery,
)
from .regime_map import (
    RegimeMapConfig,
    format_regime_map,
    plot_regime_map,
    run_regime_map,
)
from .reporting import (
    format_summary,
    write_bifurcation_json,
    write_causal_json,
    write_csv,
    write_json,
    write_koopman_json,
    write_information_json,
    write_mechanism_json,
    write_recovery_json,
    write_regime_map_json,
    write_summary,
)
from .sysid import SysIDConfig, identify_dynamics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="psychedelic-sim",
        description=(
            "Sweep theta through a continuous-time cognitive dynamical system "
            "and classify stable, multistable, and chaotic regimes."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default="intense",
        help="target theta profile (default: intense)",
    )
    parser.add_argument(
        "--start-profile",
        choices=tuple(PROFILES),
        default="baseline",
        help="starting theta profile (default: baseline)",
    )
    parser.add_argument("--duration", type=float, default=240.0, help="time units")
    parser.add_argument("--dt", type=float, default=0.01, help="integration step")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--checkpoints",
        type=int,
        default=8,
        help="fixed-theta checkpoints along the sweep",
    )
    parser.add_argument(
        "--n-starts",
        type=int,
        default=16,
        help="initial states per attractor analysis",
    )
    parser.add_argument(
        "--transient-steps",
        type=int,
        default=6000,
        help="steps discarded before clustering",
    )
    parser.add_argument(
        "--lyapunov-steps",
        type=int,
        default=2500,
        help="tangent-space steps for the Lyapunov estimate",
    )
    parser.add_argument(
        "--lyapunov-starts",
        type=int,
        default=3,
        help="number of probes for the largest Lyapunov exponent",
    )
    parser.add_argument(
        "--cluster-tolerance",
        type=float,
        default=0.4,
        help="endpoint clustering distance",
    )
    parser.add_argument(
        "--chaos-threshold",
        type=float,
        default=0.02,
        help="Lyapunov threshold for the chaotic label",
    )
    parser.add_argument(
        "--settle-alpha",
        type=float,
        default=0.45,
        help="where to settle after the peak, as a fraction of the baseline->target ramp",
    )
    parser.add_argument(
        "--record-every",
        type=int,
        default=5,
        help="record every N integration steps",
    )
    parser.add_argument(
        "--bias-gain",
        type=float,
        default=0.25,
        help="strength of the parameter->process bias",
    )
    for name in PARAMETER_NAMES:
        parser.add_argument(
            f"--{name}",
            type=float,
            default=None,
            metavar="0..1",
            help=f"override target {name}",
        )
    parser.add_argument(
        "--format",
        choices=("summary", "csv", "json"),
        default="summary",
        help="output format",
    )
    parser.add_argument("--out", type=Path, default=None, help="output path")
    parser.add_argument("--quiet", action="store_true", help="suppress stdout summary")
    parser.add_argument(
        "--literature",
        action="store_true",
        help="print the source paper's dataset and findings summary, then exit",
    )
    parser.add_argument(
        "--brain",
        action="store_true",
        help=(
            "cross-check the paper's drug profiles against the simulator "
            "(information analysis at each profile), then exit"
        ),
    )
    parser.add_argument(
        "--phenomenology",
        action="store_true",
        help="print the state map and control-axis profile values, then exit",
    )
    parser.add_argument(
        "--sysid",
        action="store_true",
        help="identify the dynamics from simulated transitions, print the fit, then exit",
    )
    parser.add_argument(
        "--map",
        action="store_true",
        help="run the (E, C) control-space regime map on true and identified dynamics",
    )
    parser.add_argument(
        "--map-grid",
        type=int,
        default=5,
        help="grid points per axis for --map (default: 5)",
    )
    parser.add_argument(
        "--map-dynamics",
        choices=("both", "true"),
        default="both",
        help=(
            "compare true and identified dynamics, or sweep the true system only"
            " (default: both)"
        ),
    )
    parser.add_argument(
        "--map-e-range",
        type=float,
        nargs=2,
        default=(0.45, 0.85),
        metavar=("LOW", "HIGH"),
        help="exploration E range for --map (default: 0.45 0.85)",
    )
    parser.add_argument(
        "--map-c-range",
        type=float,
        nargs=2,
        default=(0.45, 0.85),
        metavar=("LOW", "HIGH"),
        help="coupling C range for --map (default: 0.45 0.85)",
    )
    parser.add_argument(
        "--sysid-degree",
        type=int,
        default=3,
        help="polynomial degree for --sysid and --map (default: 3)",
    )
    parser.add_argument(
        "--recovery",
        action="store_true",
        help="measure perturbation recovery time along one axis (critical slowing down)",
    )
    parser.add_argument(
        "--recovery-axis",
        choices=PARAMETER_NAMES,
        default="E",
        help="control axis to sweep for --recovery (default: E)",
    )
    parser.add_argument(
        "--recovery-range",
        type=float,
        nargs=2,
        default=(0.40, 0.60),
        metavar=("LOW", "HIGH"),
        help="axis range for --recovery (default: 0.40 0.60)",
    )
    parser.add_argument(
        "--recovery-grid",
        type=int,
        default=9,
        help="number of axis values for --recovery (default: 9)",
    )
    parser.add_argument(
        "--recovery-perturb",
        type=float,
        default=0.1,
        help="perturbation size delta for --recovery (default: 0.1)",
    )
    parser.add_argument(
        "--recovery-tolerance",
        type=float,
        default=0.1,
        help="return threshold as a fraction of delta (default: 0.1)",
    )
    parser.add_argument(
        "--recovery-settle",
        type=int,
        default=3000,
        help="settling steps before each kick (default: 3000)",
    )
    parser.add_argument(
        "--recovery-max-steps",
        type=int,
        default=10000,
        help="integration budget before declaring no recovery (default: 10000)",
    )
    parser.add_argument(
        "--recovery-trials",
        type=int,
        default=4,
        help="perturbation trials per axis value (default: 4)",
    )
    parser.add_argument(
        "--bifurcation",
        action="store_true",
        help="sweep one axis and scatter the attractor state (bifurcation diagram)",
    )
    parser.add_argument(
        "--bifurcation-axis",
        choices=PARAMETER_NAMES,
        default="C",
        help="control axis to sweep for --bifurcation (default: C)",
    )
    parser.add_argument(
        "--bifurcation-range",
        type=float,
        nargs=2,
        default=(0.05, 0.90),
        metavar=("LOW", "HIGH"),
        help="axis range for --bifurcation (default: 0.05 0.90)",
    )
    parser.add_argument(
        "--bifurcation-grid",
        type=int,
        default=40,
        help="number of axis values for --bifurcation (default: 40)",
    )
    parser.add_argument(
        "--bifurcation-observable",
        choices=OBSERVABLES,
        default="S",
        help="attractor observable for --bifurcation (default: S)",
    )
    parser.add_argument(
        "--bifurcation-branches",
        type=int,
        default=4,
        help="initial conditions tracked per axis value (default: 4)",
    )
    parser.add_argument(
        "--bifurcation-settle",
        type=int,
        default=4000,
        help="settling steps before sampling (default: 4000)",
    )
    parser.add_argument(
        "--bifurcation-samples",
        type=int,
        default=120,
        help="samples recorded per branch (default: 120)",
    )
    parser.add_argument(
        "--bifurcation-sample-every",
        type=int,
        default=5,
        help="steps between recorded samples (default: 5)",
    )
    parser.add_argument(
        "--mechanism",
        action="store_true",
        help=(
            "reverse-engineer the C-driven association transition with"
            " ablations and a minimal reconstruction"
        ),
    )
    parser.add_argument(
        "--mechanism-range",
        type=float,
        nargs=2,
        default=(0.40, 0.60),
        metavar=("LOW", "HIGH"),
        help="coupling range for --mechanism (default: 0.40 0.60)",
    )
    parser.add_argument(
        "--mechanism-grid",
        type=int,
        default=13,
        help="number of coupling values for --mechanism (default: 13)",
    )
    parser.add_argument(
        "--mechanism-starts",
        type=int,
        default=4,
        help="initial conditions per point for --mechanism (default: 4)",
    )
    parser.add_argument(
        "--mechanism-settle",
        type=int,
        default=6000,
        help="settling steps before sampling (default: 6000)",
    )
    parser.add_argument(
        "--causal",
        action="store_true",
        help=(
            "run do(C), do(E), do(R) interventions and estimate interaction"
            " terms and the exploration threshold"
        ),
    )
    parser.add_argument(
        "--causal-c-levels",
        type=float,
        nargs=2,
        default=(0.45, 0.55),
        metavar=("LOW", "HIGH"),
        help="do(C) levels for --causal (default: 0.45 0.55)",
    )
    parser.add_argument(
        "--causal-e-levels",
        type=float,
        nargs=2,
        default=(0.46, 0.56),
        metavar=("LOW", "HIGH"),
        help="do(E) levels for --causal (default: 0.46 0.56)",
    )
    parser.add_argument(
        "--causal-r-levels",
        type=float,
        nargs=2,
        default=(0.35, 0.65),
        metavar=("LOW", "HIGH"),
        help="do(R) levels for --causal (default: 0.35 0.65)",
    )
    parser.add_argument(
        "--causal-starts",
        type=int,
        default=6,
        help="initial conditions per intervention cell (default: 6)",
    )
    parser.add_argument(
        "--causal-settle",
        type=int,
        default=6000,
        help="settling steps before sampling (default: 6000)",
    )
    parser.add_argument(
        "--causal-samples",
        type=int,
        default=200,
        help="trajectory samples per intervention cell (default: 200)",
    )
    parser.add_argument(
        "--causal-threshold",
        type=float,
        default=0.01,
        help="novelty threshold for E* detection (default: 0.01)",
    )
    parser.add_argument(
        "--causal-threshold-range",
        type=float,
        nargs=2,
        default=(0.46, 0.58),
        metavar=("LOW", "HIGH"),
        help="E range for the threshold sweep (default: 0.46 0.58)",
    )
    parser.add_argument(
        "--causal-threshold-grid",
        type=int,
        default=5,
        help="E values in the threshold sweep (default: 5)",
    )
    parser.add_argument(
        "--koopman",
        action="store_true",
        help=(
            "estimate the Koopman/EDMD operator across coupling and locate"
            " the mode that crosses the unit circle"
        ),
    )
    parser.add_argument(
        "--koopman-range",
        type=float,
        nargs=2,
        default=(0.40, 0.60),
        metavar=("LOW", "HIGH"),
        help="coupling range for --koopman (default: 0.40 0.60)",
    )
    parser.add_argument(
        "--koopman-grid",
        type=int,
        default=13,
        help="number of coupling values for --koopman (default: 13)",
    )
    parser.add_argument(
        "--koopman-degree",
        type=int,
        choices=(1, 2),
        default=2,
        help="observable degree for --koopman (default: 2)",
    )
    parser.add_argument(
        "--koopman-radius",
        type=float,
        default=0.01,
        help="sampling radius around the fixed point (default: 0.01)",
    )
    parser.add_argument(
        "--koopman-samples",
        type=int,
        default=1500,
        help="one-step pairs per coupling value (default: 1500)",
    )
    parser.add_argument(
        "--koopman-modes",
        type=int,
        default=4,
        help="fundamental modes reported per coupling value (default: 4)",
    )
    parser.add_argument(
        "--information",
        action="store_true",
        help=(
            "measure mutual information, transfer entropy, and graph structure"
            " across the coupling transition"
        ),
    )
    parser.add_argument(
        "--info-range",
        type=float,
        nargs=2,
        default=(0.40, 0.60),
        metavar=("LOW", "HIGH"),
        help="coupling range for --information (default: 0.40 0.60)",
    )
    parser.add_argument(
        "--info-grid",
        type=int,
        default=9,
        help="number of coupling values for --information (default: 9)",
    )
    parser.add_argument(
        "--info-samples",
        type=int,
        default=1200,
        help="trajectory samples per coupling value (default: 1200)",
    )
    parser.add_argument(
        "--info-bins",
        type=int,
        default=8,
        help="quantile bins for information estimates (default: 8)",
    )
    parser.add_argument(
        "--info-settle",
        type=int,
        default=4000,
        help="settling steps before sampling (default: 4000)",
    )
    parser.add_argument(
        "--info-e",
        type=float,
        default=0.50,
        help="exploration level E during the information scan (default: 0.50; use -1 for baseline)",
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help=(
            "fit the simulator's control axes to EEG effect sizes from a "
            "feature table, then exit"
        ),
    )
    parser.add_argument(
        "--fit-input",
        default="features/features.csv",
        help="feature CSV produced by scripts/fetch_features.py",
    )
    parser.add_argument(
        "--fit-out",
        type=Path,
        default=Path("outputs/fit"),
        help="directory for fit.json and fit.png (default: outputs/fit)",
    )
    parser.add_argument(
        "--fit-min-subjects",
        type=int,
        default=3,
        help="minimum paired subjects per drug (default: 3)",
    )
    parser.add_argument(
        "--fit-settle-steps",
        type=int,
        default=3000,
        help="simulator settling steps per candidate (default: 3000)",
    )
    parser.add_argument(
        "--fit-sample-steps",
        type=int,
        default=2000,
        help="simulator sampling steps per candidate (default: 2000)",
    )
    parser.add_argument(
        "--fit-n-baseline",
        type=int,
        default=6,
        help="placebo simulations used for standardisation (default: 6)",
    )
    parser.add_argument(
        "--fit-n-candidate",
        type=int,
        default=1,
        help="simulations averaged per candidate point (default: 1)",
    )
    parser.add_argument(
        "--fit-n-design",
        type=int,
        default=12,
        help="control-vector draws used for the response scale (default: 12)",
    )
    parser.add_argument(
        "--fit-baseline-noise",
        type=float,
        default=0.15,
        help="stochastic N during fitting (default: 0.15)",
    )
    parser.add_argument(
        "--fit-regularization",
        type=float,
        default=0.02,
        help="prior pull toward the literature profile (default: 0.02)",
    )
    parser.add_argument(
        "--fit-maxiter",
        type=int,
        default=40,
        help="Powell iterations per start (default: 40)",
    )
    parser.add_argument(
        "--fit-maxfev",
        type=int,
        default=120,
        help="function evaluations per start (default: 120)",
    )
    return parser


def _axis_values(low: float, high: float, count: int) -> tuple[float, ...]:
    if not 0.0 <= float(low) <= float(high) <= 1.0:
        raise ValueError("axis range must satisfy 0 <= low <= high <= 1")
    if count < 1:
        raise ValueError("grid size must be at least 1")
    if count == 1:
        return (float(low),)
    step = (float(high) - float(low)) / (count - 1)
    return tuple(float(low) + step * index for index in range(count))


def _run_sysid(args: argparse.Namespace) -> int:
    try:
        result = identify_dynamics(
            SysIDConfig(degree=args.sysid_degree, seed=args.seed)
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    print(result.format())
    return 0


def _run_fit(args: argparse.Namespace) -> int:
    source = Path(args.fit_input)
    if not source.exists():
        raise SystemExit(
            f"error: feature table not found: {source}. "
            "Run scripts/fetch_features.py first."
        )
    rows = load_feature_rows(source)
    try:
        effects = empirical_effects_from_rows(
            rows, min_subjects=args.fit_min_subjects
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if not effects:
        raise SystemExit(
            "error: no drug has paired placebo/drug rows in the feature table"
        )
    config = FitConfig(
        seed=args.seed,
        settle_steps=args.fit_settle_steps,
        sample_steps=args.fit_sample_steps,
        n_baseline=args.fit_n_baseline,
        n_candidate=args.fit_n_candidate,
        n_design=args.fit_n_design,
        baseline_noise=args.fit_baseline_noise,
        regularization=args.fit_regularization,
        maxiter=args.fit_maxiter,
        maxfev=args.fit_maxfev,
        min_subjects=args.fit_min_subjects,
    )
    if not args.quiet:
        print(
            f"Fitting {', '.join(sorted(effects))} from {source} "
            f"(seed {config.seed})...",
            flush=True,
        )
    try:
        result = fit_profiles(
            effects, config=config, input_path=str(source)
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    print(format_fit(result))
    destination = Path(args.fit_out)
    json_path = write_fit_json(result, destination / "fit.json")
    plot_path = plot_fit(result, destination / "fit.png")
    if not args.quiet:
        print(f"\nWrote {json_path}")
        print(f"Wrote {plot_path}")
    return 0


def _run_map(args: argparse.Namespace) -> int:
    try:
        e_values = _axis_values(
            args.map_e_range[0], args.map_e_range[1], args.map_grid
        )
        c_values = _axis_values(
            args.map_c_range[0], args.map_c_range[1], args.map_grid
        )
        config = RegimeMapConfig(
            e_values=e_values,
            c_values=c_values,
            seed=args.seed,
            compare_identified=args.map_dynamics == "both",
            sysid=SysIDConfig(degree=args.sysid_degree, seed=args.seed),
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    if not args.quiet:
        if config.compare_identified:
            lead = (
                f"Identifying dynamics ({config.sysid.n_trajectories}"
                f" trajectories x {config.sysid.steps} steps)"
            )
        else:
            lead = "Sweeping true dynamics only"
        print(
            f"{lead} over {len(e_values)}x{len(c_values)} grid points...",
            flush=True,
        )

    def progress(done: int, total: int, point) -> None:
        if not args.quiet:
            estimated = (
                ""
                if point.estimated is None
                else f"  estimated={point.estimated.regime}"
            )
            print(
                f"  [{done:>3}/{total}] E={point.e:.2f} C={point.c:.2f}"
                f"  true={point.true.regime:<11}{estimated}",
                flush=True,
            )

    result = run_regime_map(config, progress=progress)

    if not args.quiet:
        print()
        print(format_regime_map(result))

    output = args.out
    if output is None and args.format == "json":
        output = Path("outputs") / f"regime_map_{args.seed}.json"
    if output is not None:
        if args.format == "csv":
            raise SystemExit("error: --map supports summary/json, not csv")
        path = write_regime_map_json(result, output)
        if not args.quiet:
            print(f"\nWrote {path}")
    figure_path = (
        args.out.with_suffix(".png")
        if args.out is not None
        else Path("outputs") / f"regime_map_{args.seed}.png"
    )
    figure = plot_regime_map(result, figure_path)
    if not args.quiet:
        print(f"\nWrote {figure}")
    return 0


def _run_recovery(args: argparse.Namespace) -> int:
    try:
        low, high = args.recovery_range
        config = RecoveryConfig(
            axis=args.recovery_axis,
            low=low,
            high=high,
            grid=args.recovery_grid,
            dt=args.dt,
            settle_steps=args.recovery_settle,
            perturb=args.recovery_perturb,
            tolerance=args.recovery_tolerance,
            max_steps=args.recovery_max_steps,
            n_trials=args.recovery_trials,
            seed=args.seed,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    if not args.quiet:
        print(
            f"Sweeping {config.axis} from {config.low:g} to {config.high:g}"
            f" ({config.grid} points, {config.n_trials} kicks each,"
            f" delta={config.perturb:g})...",
            flush=True,
        )

    def progress(done: int, total: int, point) -> None:
        if not args.quiet:
            tau = "-" if point.tau_median is None else f"{point.tau_median:.3f}"
            print(
                f"  [{done:>3}/{total}] {config.axis}={point.value:.3f}"
                f"  tau={tau}  recovered={point.n_recovered}/{point.n_trials}"
                f"  max|x|/d={point.max_ratio:.2f}",
                flush=True,
            )

    result = run_recovery(config, progress=progress)

    if not args.quiet:
        print()
        print(format_recovery(result))

    output = args.out
    if output is None and args.format == "json":
        output = Path("outputs") / f"recovery_{config.axis}_{args.seed}.json"
    if output is not None:
        if args.format == "csv":
            raise SystemExit("error: --recovery supports summary/json, not csv")
        path = write_recovery_json(result, output)
        if not args.quiet:
            print(f"\nWrote {path}")
    figure_path = (
        args.out.with_suffix(".png")
        if args.out is not None
        else Path("outputs") / f"recovery_{config.axis}_{args.seed}.png"
    )
    figure = plot_recovery(result, figure_path)
    if not args.quiet:
        print(f"\nWrote {figure}")
    return 0


def _run_bifurcation(args: argparse.Namespace) -> int:
    try:
        low, high = args.bifurcation_range
        config = BifurcationConfig(
            axis=args.bifurcation_axis,
            low=low,
            high=high,
            grid=args.bifurcation_grid,
            observable=args.bifurcation_observable,
            branches=args.bifurcation_branches,
            dt=args.dt,
            settle_steps=args.bifurcation_settle,
            samples=args.bifurcation_samples,
            sample_every=args.bifurcation_sample_every,
            seed=args.seed,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    if not args.quiet:
        print(
            f"Sweeping {config.axis} from {config.low:g} to {config.high:g}"
            f" ({config.grid} values, {config.branches} branches,"
            f" observable={config.observable})...",
            flush=True,
        )

    def progress(done: int, total: int, item) -> None:
        if not args.quiet:
            print(
                f"  [{done:>3}/{total}] {config.axis}={item.value:.3f}"
                f"  y=[{item.y_min:.3f}, {item.y_max:.3f}]"
                f"  spread={item.spread:.3f}",
                flush=True,
            )

    result = run_bifurcation(config, progress=progress)

    if not args.quiet:
        print()
        print(format_bifurcation(result))

    output = args.out
    if output is None and args.format == "json":
        output = Path("outputs") / f"bifurcation_{config.axis}_{args.seed}.json"
    if output is not None:
        if args.format == "csv":
            raise SystemExit("error: --bifurcation supports summary/json, not csv")
        path = write_bifurcation_json(result, output)
        if not args.quiet:
            print(f"\nWrote {path}")
    figure_path = (
        args.out.with_suffix(".png")
        if args.out is not None
        else Path("outputs") / f"bifurcation_{config.axis}_{args.seed}.png"
    )
    figure = plot_bifurcation(result, figure_path)
    if not args.quiet:
        print(f"\nWrote {figure}")
    return 0


def _run_mechanism(args: argparse.Namespace) -> int:
    try:
        low, high = args.mechanism_range
        config = MechanismConfig(
            low=low,
            high=high,
            grid=args.mechanism_grid,
            seed=args.seed,
            settle_steps=args.mechanism_settle,
            n_starts=args.mechanism_starts,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    if not args.quiet:
        print(
            f"Scanning C from {config.low:g} to {config.high:g}"
            f" ({config.grid} values) and measuring association...",
            flush=True,
        )

    def progress(done: int, total: int, point) -> None:
        if not args.quiet:
            print(
                f"  [{done:>3}/{total}] C={point.c:.3f}"
                f"  association={point.association:.3f}"
                f"  regime={point.regime:<11}"
                f"  attractors={point.n_attractors}",
                flush=True,
            )

    def ablation_progress(done: int, total: int, label: str) -> None:
        if not args.quiet:
            print(f"  [{done:>3}/{total}] ablation: {label}", flush=True)

    result = run_mechanism(
        config, progress=progress, ablation_progress=ablation_progress
    )

    if not args.quiet:
        print()
        print(format_mechanism(result))

    output = args.out
    if output is None and args.format == "json":
        output = Path("outputs") / f"mechanism_{args.seed}.json"
    if output is not None:
        if args.format == "csv":
            raise SystemExit("error: --mechanism supports summary/json, not csv")
        path = write_mechanism_json(result, output)
        if not args.quiet:
            print(f"\nWrote {path}")
    figure_path = (
        args.out.with_suffix(".png")
        if args.out is not None
        else Path("outputs") / f"mechanism_{args.seed}.png"
    )
    figure = plot_mechanism(result, figure_path)
    if not args.quiet:
        print(f"\nWrote {figure}")
    return 0


def _run_causal(args: argparse.Namespace) -> int:
    try:
        config = CausalConfig(
            c_levels=tuple(args.causal_c_levels),
            e_levels=tuple(args.causal_e_levels),
            r_levels=tuple(args.causal_r_levels),
            seed=args.seed,
            n_starts=args.causal_starts,
            settle_steps=args.causal_settle,
            samples=args.causal_samples,
            novelty_threshold=args.causal_threshold,
            threshold_e_range=tuple(args.causal_threshold_range),
            threshold_grid=args.causal_threshold_grid,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    if not args.quiet:
        print(
            "Running do-interventions over"
            f" C={config.c_levels}, E={config.e_levels}, R={config.r_levels}"
            " and scanning the exploration threshold...",
            flush=True,
        )

    def progress(done: int, total: int, label: str) -> None:
        if not args.quiet:
            print(f"  [{done:>3}/{total}] {label}", flush=True)

    result = run_causal(config, progress=progress)

    if not args.quiet:
        print()
        print(format_causal(result))

    output = args.out
    if output is None and args.format == "json":
        output = Path("outputs") / f"causal_{args.seed}.json"
    if output is not None:
        if args.format == "csv":
            raise SystemExit("error: --causal supports summary/json, not csv")
        path = write_causal_json(result, output)
        if not args.quiet:
            print(f"\nWrote {path}")
    figure_path = (
        args.out.with_suffix(".png")
        if args.out is not None
        else Path("outputs") / f"causal_{args.seed}.png"
    )
    figure = plot_causal(result, figure_path)
    if not args.quiet:
        print(f"\nWrote {figure}")
    return 0


def _run_koopman(args: argparse.Namespace) -> int:
    try:
        low, high = args.koopman_range
        config = KoopmanConfig(
            low=low,
            high=high,
            grid=args.koopman_grid,
            degree=args.koopman_degree,
            radius=args.koopman_radius,
            samples=args.koopman_samples,
            seed=args.seed,
            mode_count=args.koopman_modes,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    if not args.quiet:
        print(
            f"Estimating the Koopman operator from C={config.low:g}"
            f" to {config.high:g} ({config.grid} values)...",
            flush=True,
        )

    def progress(done: int, total: int, spectrum) -> None:
        if not args.quiet:
            top = spectrum.modes[0] if spectrum.modes else None
            wavenumber = "-" if top is None else f"k={top.wavenumber}"
            print(
                f"  [{done:>3}/{total}] C={spectrum.c:.3f}"
                f"  rho={spectrum.spectral_radius:.7f}"
                f"  growth={spectrum.growth_rate:+.5f}"
                f"  {wavenumber}",
                flush=True,
            )

    result = run_koopman(config, progress=progress)

    if not args.quiet:
        print()
        print(format_koopman(result))

    output = args.out
    if output is None and args.format == "json":
        output = Path("outputs") / f"koopman_{args.seed}.json"
    if output is not None:
        if args.format == "csv":
            raise SystemExit("error: --koopman supports summary/json, not csv")
        path = write_koopman_json(result, output)
        if not args.quiet:
            print(f"\nWrote {path}")
    figure_path = (
        args.out.with_suffix(".png")
        if args.out is not None
        else Path("outputs") / f"koopman_{args.seed}.png"
    )
    figure = plot_koopman(result, figure_path)
    if not args.quiet:
        print(f"\nWrote {figure}")
    return 0


def _run_information(args: argparse.Namespace) -> int:
    try:
        low, high = args.info_range
        e_level = None if args.info_e is None or args.info_e < 0 else float(args.info_e)
        config = InformationConfig(
            low=low,
            high=high,
            grid=args.info_grid,
            seed=args.seed,
            sample_steps=args.info_samples,
            bins=args.info_bins,
            settle_steps=args.info_settle,
            e_level=e_level,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    if not args.quiet:
        print(
            f"Measuring information flow from C={config.low:g}"
            f" to {config.high:g} ({config.grid} values)...",
            flush=True,
        )

    def progress(done: int, total: int, point) -> None:
        if not args.quiet:
            print(
                f"  [{done:>3}/{total}] C={point.c:.3f}"
                f"  MI={point.mean_mi:.4f}"
                f"  TE={point.mean_transfer_entropy:.4f}"
                f"  Hrate={point.mean_entropy_rate:.4f}"
                f"  Q={point.modularity:.3f}",
                flush=True,
            )

    result = run_information(config, progress=progress)

    if not args.quiet:
        print()
        print(format_information(result))

    output = args.out
    if output is None and args.format == "json":
        output = Path("outputs") / f"information_{args.seed}.json"
    if output is not None:
        if args.format == "csv":
            raise SystemExit("error: --information supports summary/json, not csv")
        path = write_information_json(result, output)
        if not args.quiet:
            print(f"\nWrote {path}")
    figure_path = (
        args.out.with_suffix(".png")
        if args.out is not None
        else Path("outputs") / f"information_{args.seed}.png"
    )
    figure = plot_information(result, figure_path)
    if not args.quiet:
        print(f"\nWrote {figure}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    quick_modes = {
        "--literature": args.literature,
        "--brain": args.brain,
        "--phenomenology": args.phenomenology,
        "--sysid": args.sysid,
        "--map": args.map,
        "--recovery": args.recovery,
        "--bifurcation": args.bifurcation,
        "--mechanism": args.mechanism,
        "--causal": args.causal,
        "--koopman": args.koopman,
        "--information": args.information,
        "--fit": args.fit,
    }
    if sum(bool(value) for value in quick_modes.values()) > 1:
        parser.error(
            "choose only one of " + ", ".join(quick_modes)
        )

    if args.literature:
        print(format_literature())
        return 0

    if args.brain:
        print(format_brain(run_brain()))
        return 0

    if args.phenomenology:
        print(format_phenomenology())
        return 0

    if args.sysid:
        return _run_sysid(args)

    if args.map:
        return _run_map(args)

    if args.recovery:
        return _run_recovery(args)

    if args.bifurcation:
        return _run_bifurcation(args)

    if args.mechanism:
        return _run_mechanism(args)

    if args.causal:
        return _run_causal(args)

    if args.koopman:
        return _run_koopman(args)

    if args.information:
        return _run_information(args)

    if args.fit:
        return _run_fit(args)

    try:
        target = get_profile(args.profile).as_array()
        for i, name in enumerate(PARAMETER_NAMES):
            value = getattr(args, name)
            if value is not None:
                target[i] = value

        config = ExperimentConfig(
            duration=args.duration,
            dt=args.dt,
            seed=args.seed,
            profile=args.profile,
            start_profile=args.start_profile,
            target_params=tuple(float(value) for value in target),
            checkpoints=args.checkpoints,
            n_starts=args.n_starts,
            transient_steps=args.transient_steps,
            lyapunov_steps=args.lyapunov_steps,
            lyapunov_starts=args.lyapunov_starts,
            cluster_tolerance=args.cluster_tolerance,
            chaos_threshold=args.chaos_threshold,
            settle_alpha=args.settle_alpha,
            record_every=args.record_every,
            bias_gain=args.bias_gain,
        )
        if not args.quiet:
            print(
                f"Running {config.checkpoints} fixed-theta checkpoints "
                f"with {config.n_starts} starts each...",
                flush=True,
            )
        result = run_experiment(config)
    except ValueError as exc:
        parser.error(str(exc))

    if not args.quiet:
        print()
        print(format_summary(result))

    output = args.out
    if output is None and args.format in {"csv", "json"}:
        output = Path("outputs") / f"experiment_{args.profile}_{args.seed}.{args.format}"

    if output is not None:
        if args.format == "csv":
            paths = write_csv(result, output)
            if not args.quiet:
                print(f"\nWrote {paths[0]}")
                print(f"Wrote {paths[1]}")
        elif args.format == "json":
            path = write_json(result, output)
            if not args.quiet:
                print(f"\nWrote {path}")
        else:
            path = write_summary(result, output)
            if not args.quiet:
                print(f"\nWrote {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
