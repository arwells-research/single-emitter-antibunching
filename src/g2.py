# src/g2.py
"""
g2.py

Timestamp-based estimators for intensity autocorrelation g^(2)(tau).

This module is intentionally agnostic about "photons" vs. "events".
It takes event timestamps (float seconds or int nanoseconds converted to float)
and computes a normalized coincidence rate vs delay tau.

Notes:
- For a stationary Poisson process, g2(tau) ~= 1 for tau > 0.
- For a refractory renewal process (dead time), g2(tau) shows a dip near 0.
- For clustered (bunched) processes, g2(tau) shows excess near 0.

This estimator uses event-pair histograms within a max lag window.
It is O(N * neighbors) and is fine for moderate event counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class G2Result:
    tau_centers: np.ndarray
    g2: np.ndarray
    counts: np.ndarray
    rate_hz: float
    T_obs_s: float


def _as_sorted_1d_times(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t)
    if t.ndim != 1:
        raise ValueError("timestamps must be a 1D array")
    if len(t) < 2:
        raise ValueError("need at least 2 timestamps")
    t = t.astype(float, copy=False)
    t = np.sort(t)
    # drop exact duplicates (can happen after quantization); keep stability
    t = np.unique(t)
    if len(t) < 2:
        raise ValueError("timestamps degenerate after uniquing")
    return t


def estimate_g2(
    timestamps: np.ndarray,
    tau_max: float,
    nbins: int,
    *,
    exclude_tau0: bool = True,
) -> G2Result:
    """
    Estimate g^(2)(tau) from event timestamps for tau in (0, tau_max].

    Parameters
    ----------
    timestamps : array-like
        Event times in seconds (float) or any unit as long as tau_max matches.
    tau_max : float
        Maximum lag for g2.
    nbins : int
        Number of bins in (0, tau_max].
    exclude_tau0 : bool
        If True, ignore tau=0 bin contributions (self-pairs not counted anyway).

    Returns
    -------
    G2Result
        tau_centers, g2(tau), raw pair counts per bin, mean rate, observation time.
    """
    if tau_max <= 0:
        raise ValueError("tau_max must be > 0")
    if nbins < 5:
        raise ValueError("nbins too small; use >= 5")

    t = _as_sorted_1d_times(timestamps)

    T_obs = float(t[-1] - t[0])
    if T_obs <= 0:
        raise ValueError("observation time must be > 0")

    N = len(t)
    rate = (N - 1) / T_obs  # conservative: uses intervals; close to N/T_obs for large N
    if rate <= 0:
        raise ValueError("computed non-positive rate")

    # histogram bins over (0, tau_max]
    edges = np.linspace(0.0, tau_max, nbins + 1, dtype=float)
    counts = np.zeros(nbins, dtype=np.int64)

    # Pair counting: for each i, count deltas to later events within tau_max.
    # This counts each pair once.
    j0 = 1
    for i in range(N - 1):
        if j0 < i + 1:
            j0 = i + 1
        # advance j until within range
        j = j0
        # find max j such that t[j] - t[i] <= tau_max
        # linear scan is ok for now; if needed we can use np.searchsorted
        while j < N and (t[j] - t[i]) <= tau_max:
            dt = t[j] - t[i]
            # bin index: dt in (0, tau_max]
            k = int(np.searchsorted(edges, dt, side="right") - 1)
            if 0 <= k < nbins:
                counts[k] += 1
            j += 1
        j0 = i + 1  # safe monotonic lower bound

    # Normalize to obtain g2:
    # Expected pair count in bin k for stationary Poisson:
    #   E[counts_k] ≈ rate^2 * T_obs * Δτ_k
    # where Δτ_k is bin width. This follows from coincidence density rate^2.
    widths = np.diff(edges)
    expected = (rate * rate) * T_obs * widths

    # Avoid division by 0 (should not happen with positive widths)
    g2 = counts.astype(float) / expected

    # Optionally drop the first bin if user wants to avoid any near-zero artifacts
    if exclude_tau0:
        # Keep all bins; we are not including self-pairs anyway.
        pass

    tau_centers = 0.5 * (edges[:-1] + edges[1:])

    return G2Result(
        tau_centers=tau_centers,
        g2=g2,
        counts=counts,
        rate_hz=rate,
        T_obs_s=T_obs,
    )


def downsample_events(
    timestamps: np.ndarray,
    keep_prob: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate detection inefficiency by randomly discarding events.

    keep_prob in (0,1].
    """
    if not (0 < keep_prob <= 1.0):
        raise ValueError("keep_prob must be in (0,1]")
    t = _as_sorted_1d_times(timestamps)
    rng = rng or np.random.default_rng()
    mask = rng.random(len(t)) < keep_prob
    t2 = t[mask]
    if len(t2) < 2:
        raise ValueError("downsampling removed too many events")
    return t2