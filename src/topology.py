"""
topology.py

Topological excitation number (n_exc) computation for DFT Layer-1.

This module defines a robust winding-number extractor based on
phase unwrapping along a closed contour.

Design principles:
- No branch-cut artifacts
- Contour invariance (within reason)
- Integer stability under perturbation
- Explicit failure if topology is ill-defined
"""

import numpy as np


class TopologyError(RuntimeError):
    """Raised when topological index cannot be determined robustly."""
    pass


def unwrap_phase_1d(phases):
    """
    Unwrap a 1D array of phases in radians.

    Parameters
    ----------
    phases : np.ndarray
        Array of phase values in [-pi, pi].

    Returns
    -------
    unwrapped : np.ndarray
        Phase-unwrapped array.
    """
    return np.unwrap(phases)


def compute_winding_from_phases(phases):
    """
    Compute winding number from unwrapped phase samples
    along a closed contour.

    Parameters
    ----------
    phases : np.ndarray
        Phase samples along contour, ordered and closed
        (last point connects to first).

    Returns
    -------
    n_exc : int
        Integer winding number.

    Raises
    ------
    TopologyError
        If winding is not close to an integer.
    """
    if len(phases) < 3:
        raise TopologyError("Contour too short to define winding.")

    # unwrap
    unwrapped = unwrap_phase_1d(phases)

    # total phase change around loop
    delta = unwrapped[-1] - unwrapped[0]

    n = delta / (2.0 * np.pi)

    n_round = int(np.round(n))
    if not np.isclose(n, n_round, atol=1e-2):
        raise TopologyError(
            f"Winding not integer-stable: raw={n:.6f}, rounded={n_round}"
        )

    return n_round


def extract_phase_field(psi):
    """
    Extract phase field θ(x) from complex field ψ(x).

    Parameters
    ----------
    psi : np.ndarray (complex)
        DFT field configuration.

    Returns
    -------
    theta : np.ndarray
        Phase field in radians.
    """
    if not np.iscomplexobj(psi):
        raise ValueError("psi must be complex-valued.")
    return np.angle(psi)


def compute_n_exc(
    psi,
    contour_indices,
):
    """
    Compute topological excitation number n_exc from ψ(x).

    Parameters
    ----------
    psi : np.ndarray (complex)
        DFT field configuration (2D or higher).
    contour_indices : list of tuple
        Ordered list of indices defining a closed contour
        enclosing the excitation core.

    Returns
    -------
    n_exc : int
        Topological excitation number.

    Raises
    ------
    TopologyError
        If winding cannot be determined robustly.
    """
    theta = extract_phase_field(psi)

    # collect phase samples along contour
    phases = np.array([theta[idx] for idx in contour_indices])

    return compute_winding_from_phases(phases)