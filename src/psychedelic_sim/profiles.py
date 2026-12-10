"""Named target profiles for the ten-axis model.

The profiles implement the computational-phenomenology map:

* ``baseline`` and the three dose-escalation levels (``mild``, ``moderate``,
  ``intense``) are abstract controls;
* ``lsd``, ``psilocybin``, ``dmt``, ``mescaline``, ``salvia``, ``ketamine``,
  ``mdma``, ``dream``, ``meditative``, ``mania``, ``ocd`` and ``flow`` encode
  the qualitative perturbations in that map;
* ``ayahuasca`` is an additional profile from the mega-analysis, where it was
  the most idiosyncratic drug (reduced between-network coupling).

The profiles are interpretive. They are not fitted to empirical effect sizes.
"""

from __future__ import annotations

from .params import PARAMETER_NAMES, ParameterTarget

DOSE_PROFILES: dict[str, ParameterTarget] = {
    "baseline": ParameterTarget(),
    "mild": ParameterTarget(
        P=0.45, E=0.58, R=0.55, C=0.55, A=0.46, S=0.48, M=0.52, T=0.55
    ),
    "moderate": ParameterTarget(
        P=0.34, E=0.72, R=0.50, C=0.64, A=0.36, S=0.42, G=0.55, M=0.44, T=0.60
    ),
    "intense": ParameterTarget(
        P=0.22, E=0.86, R=0.42, C=0.78, A=0.25, S=0.30, G=0.35, M=0.30, T=0.70
    ),
}

PHENOMENOLOGY_PROFILES: dict[str, ParameterTarget] = {
    # P down, E up, C up, R up -> hyper-associative.
    "lsd": ParameterTarget(P=0.28, E=0.80, R=0.75, C=0.82),
    # P down, S down, E up, plus the paper's cross-module increase.
    "psilocybin": ParameterTarget(P=0.28, E=0.82, C=0.78, S=0.25),
    # E strongly up, C strongly up, R up, G down -> rapidly reorganizing.
    "dmt": ParameterTarget(P=0.35, E=0.93, R=0.76, C=0.92, G=0.18, T=0.62),
    # Sensory gain up, plus the paper's attenuated cross-module increase.
    "mescaline": ParameterTarget(P=0.55, C=0.62, A=0.66, G=0.80),
    # S down, T down -> self-model fragmentation.
    "salvia": ParameterTarget(P=0.45, S=0.12, T=0.18),
    # C down between selected systems -> dissociation.
    "ketamine": ParameterTarget(C=0.18, R=0.35, G=0.40),
    # Social weighting up / threat weighting down: approximated via reduced
    # threat precision, social salience, self-stability and grounding.
    "mdma": ParameterTarget(P=0.38, A=0.64, S=0.60, G=0.58),
    # G down, E up, M down -> internally generated world.
    "dream": ParameterTarget(E=0.72, S=0.45, G=0.12, M=0.18),
    # A down, R down, S up -> reduced cognitive dynamics.
    "meditative": ParameterTarget(R=0.24, A=0.24, S=0.78, T=0.65),
    # E strongly up, P down, M down -> runaway associative exploration.
    "mania": ParameterTarget(P=0.24, E=0.93, R=0.60, M=0.18),
    # R up, M up, E down -> pathological attractor locking.
    "ocd": ParameterTarget(P=0.62, E=0.22, R=0.88, S=0.62, M=0.88, T=0.62),
    # A up, G up, E down -> highly stable task attractor.
    "flow": ParameterTarget(P=0.62, E=0.28, A=0.86, S=0.62, G=0.82, T=0.68),
}

#: The mega-analysis's most idiosyncratic drug: reduced between-network
#: coupling without GSR, alongside the usual relaxation of precision.
AYAHUASCA_PROFILE = ParameterTarget(
    P=0.34, E=0.70, R=0.38, C=0.36, S=0.45, G=0.45, M=0.45, T=0.58
)

DRUG_PROFILES: dict[str, ParameterTarget] = {
    "psilocybin": PHENOMENOLOGY_PROFILES["psilocybin"],
    "lsd": PHENOMENOLOGY_PROFILES["lsd"],
    "mescaline": PHENOMENOLOGY_PROFILES["mescaline"],
    "dmt": PHENOMENOLOGY_PROFILES["dmt"],
    "ayahuasca": AYAHUASCA_PROFILE,
}

PROFILES: dict[str, ParameterTarget] = {
    **DOSE_PROFILES,
    **PHENOMENOLOGY_PROFILES,
    "ayahuasca": AYAHUASCA_PROFILE,
}

#: Qualitative expectations from the computational-phenomenology map. These
#: are labels for comparison with the attractor analysis, not measurements.
PHENOMENOLOGY: dict[str, dict[str, str]] = {
    "baseline": {"perturbation": "none", "expected": "stable attractors"},
    "lsd": {"perturbation": "P down, E up, C up, R up", "expected": "hyper-associative"},
    # P down, S down, E up, plus the paper's cross-module increase.
    "psilocybin": {
        "perturbation": "P down, S down, E up, C up (paper)",
        "expected": "attractor destabilization",
    },
    "dmt": {
        "perturbation": "E up, C up, R up, G down",
        "expected": "rapidly reorganizing generative dynamics",
    },
    "mescaline": {
        "perturbation": "sensory gain up, C up (paper)",
        "expected": "perceptual amplification",
    },
    "salvia": {
        "perturbation": "S down, T down",
        "expected": "self-model fragmentation",
    },
    "ketamine": {
        "perturbation": "C down between selected systems",
        "expected": "dissociation",
    },
    "mdma": {
        "perturbation": "social weighting up, threat weighting down",
        "expected": "social-affective amplification",
    },
    "dream": {
        "perturbation": "G down, E up, M down",
        "expected": "internally generated world",
    },
    "meditative": {
        "perturbation": "A down, R down, S up",
        "expected": "reduced cognitive dynamics",
    },
    "mania": {
        "perturbation": "E up, P down, M down",
        "expected": "runaway associative exploration",
    },
    "ocd": {
        "perturbation": "R up, M up, E down",
        "expected": "pathological attractor locking",
    },
    "flow": {
        "perturbation": "A up, G up, E down",
        "expected": "highly stable task attractor",
    },
    "ayahuasca": {
        "perturbation": "P down, E up, C down, R down",
        "expected": "idiosyncratic / reduced between-network coupling",
    },
}

DEFAULT_PROFILE = "moderate"


def get_profile(name: str) -> ParameterTarget:
    try:
        return PROFILES[name]
    except KeyError as exc:
        choices = ", ".join(sorted(PROFILES))
        raise ValueError(f"unknown profile {name!r}; choose from: {choices}") from exc


def format_phenomenology() -> str:
    """Render the state map and the axis values behind every profile."""

    lines = [
        "Computational-phenomenology map",
        "=" * 86,
        f"{'state':<12} {'axis perturbation':<44} expected regime",
        "-" * 86,
    ]
    for name, entry in PHENOMENOLOGY.items():
        lines.append(
            f"{name:<12} {entry['perturbation']:<44} {entry['expected']}"
        )

    lines.extend(
        [
            "",
            "Profiles in control space (P E R C A S G M T N):",
            f"{'profile':<12} " + " ".join(f"{name:>5}" for name in PARAMETER_NAMES),
            "-" * 86,
        ]
    )
    for name, profile in PROFILES.items():
        values = " ".join(f"{value:5.2f}" for value in profile.as_array())
        lines.append(f"{name:<12} {values}")

    lines.extend(
        [
            "",
            "Low -> high polarity:",
            "  P uncertain -> rigid       E exploit -> explore",
            "  R feed-forward -> recurrent C modular -> globally coupled",
            "  A diffuse -> narrow         S fragmented -> persistent",
            "  G internally generated -> sensory constrained",
            "  M transient -> persistent   T fragmented -> continuous",
            "  N deterministic -> stochastic",
        ]
    )
    return "\n".join(lines)

