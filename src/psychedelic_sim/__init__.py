"""A continuous-time dynamical-systems model of an artificial psychedelic state."""

from .attractors import AttractorAnalysis, analyze_attractors
from .bifurcation import (
    OBSERVABLES,
    BifurcationConfig,
    BifurcationResult,
    BifurcationSlice,
    format_bifurcation,
    plot_bifurcation,
    run_bifurcation,
)
from .dynamics import CognitiveDynamics
from .experiment import ExperimentConfig, ExperimentResult, run_experiment
from .literature import (
    PAPER_CITATION,
    PAPER_DOI,
    PAPER_SHORT,
    format_literature,
    load_datasets,
    load_findings,
)
from .mechanism import (
    MechanismConfig,
    MechanismResult,
    RingDynamics,
    association,
    critical_coupling,
    differentiation,
    format_mechanism,
    plot_mechanism,
    run_mechanism,
    scan_association,
)
from .params import BASELINE_PARAMETERS, PARAMETER_NAMES, ParameterTarget
from .profiles import (
    DRUG_PROFILES,
    PHENOMENOLOGY,
    PHENOMENOLOGY_PROFILES,
    PROFILES,
    format_phenomenology,
    get_profile,
)
from .recovery import (
    RecoveryConfig,
    RecoveryPoint,
    RecoveryResult,
    format_recovery,
    measure_recovery,
    plot_recovery,
    run_recovery,
)
from .regime_map import (
    RegimeMapConfig,
    RegimeMapResult,
    RegimePoint,
    format_regime_map,
    run_regime_map,
)
from .schedule import ThetaSchedule, build_roundtrip_schedule
from .sysid import (
    PolynomialMap,
    SysIDConfig,
    SysIDResult,
    identify_dynamics,
)

__all__ = [
    "AttractorAnalysis",
    "BASELINE_PARAMETERS",
    "BifurcationConfig",
    "BifurcationResult",
    "BifurcationSlice",
    "CognitiveDynamics",
    "DRUG_PROFILES",
    "ExperimentConfig",
    "ExperimentResult",
    "OBSERVABLES",
    "MechanismConfig",
    "MechanismResult",
    "PAPER_CITATION",
    "PAPER_DOI",
    "PAPER_SHORT",
    "PARAMETER_NAMES",
    "PHENOMENOLOGY",
    "PHENOMENOLOGY_PROFILES",
    "PROFILES",
    "ParameterTarget",
    "PolynomialMap",
    "RecoveryConfig",
    "RecoveryPoint",
    "RecoveryResult",
    "RegimeMapConfig",
    "RegimeMapResult",
    "RegimePoint",
    "RingDynamics",
    "SysIDConfig",
    "SysIDResult",
    "ThetaSchedule",
    "analyze_attractors",
    "association",
    "build_roundtrip_schedule",
    "critical_coupling",
    "differentiation",
    "format_bifurcation",
    "format_literature",
    "format_mechanism",
    "format_phenomenology",
    "format_recovery",
    "format_regime_map",
    "get_profile",
    "identify_dynamics",
    "load_datasets",
    "load_findings",
    "measure_recovery",
    "plot_bifurcation",
    "plot_mechanism",
    "plot_recovery",
    "run_bifurcation",
    "run_experiment",
    "run_mechanism",
    "run_recovery",
    "run_regime_map",
    "scan_association",
]

__version__ = "0.7.0"
