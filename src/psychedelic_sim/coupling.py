"""Parameter-to-process coupling used by the cognitive dynamics.

Rows are processes, columns are the ten latent control axes:

    rows:    S, PE, SM, AT, AF, RF, EN, GI
    columns: P, E, R, C, A, S, G, M, T, N

The coefficients act on latent parameter values in ``[-1, 1]``, where
``0.5`` in normalized space becomes ``0.0`` in latent space. The N column is
zero because noise enters the dynamics directly rather than as a static bias.
"""

from __future__ import annotations

import numpy as np

from .params import PARAMETER_SIZE, PROCESS_NAMES, PROCESS_SIZE

COUPLING_MATRIX = np.array(
    [
        # P      E      R      C      A      S      G      M      T      N
        [-0.80, 0.00, 0.00, 0.10, 0.20, 0.00, 0.60, 0.00, 0.00, 0.0],  # S
        [-0.70, 0.30, -0.50, 0.10, 0.00, 0.10, 0.40, 0.00, -0.20, 0.0],  # PE
        [0.00, -0.50, 0.60, 0.20, 0.00, 0.90, -0.30, 0.40, 0.40, 0.0],  # SM
        [0.20, -0.40, 0.00, 0.20, 0.80, 0.00, 0.00, 0.00, 0.00, 0.0],  # AT
        [0.00, 0.60, 0.00, 0.50, -0.30, 0.00, -0.10, 0.30, 0.20, 0.0],  # AF
        [0.00, 0.00, 0.80, 0.30, 0.00, 0.10, 0.00, 0.60, 0.30, 0.0],  # RF
        [-0.50, 0.80, 0.00, 0.10, -0.10, 0.00, -0.20, -0.10, -0.20, 0.0],  # EN
        [0.00, -0.20, 0.30, 0.70, 0.00, 0.20, 0.10, 0.00, 0.20, 0.0],  # GI
    ],
    dtype=float,
)
COUPLING_MATRIX.setflags(write=False)

if COUPLING_MATRIX.shape != (PROCESS_SIZE, PARAMETER_SIZE):
    raise RuntimeError("coupling matrix has the wrong shape")

PROCESS_NAMES_FROM_MATRIX = PROCESS_NAMES


def process_targets(parameters: np.ndarray) -> np.ndarray:
    """Return instantaneous process targets for normalized parameters.

    This is useful for inspecting or testing the coupling map without running
    the dynamics. The result is in normalized ``[0, 1]`` space.
    """

    params = np.asarray(parameters, dtype=float)
    if params.shape != (PARAMETER_SIZE,):
        raise ValueError(f"expected {PARAMETER_SIZE} parameters, got shape {params.shape}")
    if np.any(params < 0.0) or np.any(params > 1.0):
        raise ValueError("parameters must be in [0, 1]")

    latent_parameters = 2.0 * params - 1.0
    latent_processes = COUPLING_MATRIX @ latent_parameters
    return np.clip(0.5 * (latent_processes + 1.0), 0.0, 1.0)
