#!/usr/bin/env python3
# scripts/g2_metrics.py
"""
g2_metrics.py

Small, reviewer-friendly metrics for g^(2)(tau) curves.

Why:
- "near mean" depends on an arbitrary near-window choice.
- Reviewers like crisp, interpretable scalars:
  - g2(0+) proxy: first-bin value (or min over first few bins)
  - recovery timescale: tau_half where g2 crosses some fraction (e.g., 0.5 or 0.9)

This module provides:
- g2_first_bin
- g2_min_first_k
- tau_cross(level): first tau where g2 >= level
- tau_half and tau_90 convenience wrappers

It works with the output of src.g2.estimate_g2 (tau_centers, g2 arrays).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict

import numpy as np


@dataclass
class G2ScalarMetrics:
    g2_first_bin: float
    g2_min_first_k: float
    k: int
    tau_cross_50: Optional[float]
    tau_cross_90: Optional[float]
    tau_cross_99: Optional[float]


def tau_cross(tau: np.ndarray, g2: np.ndarray, level: float) -> Optional[float]:
    """
    Return first tau where g2(tau) >= level.
    If never crosses, return None.
    """
    tau = np.asarray(tau, dtype=float)
    g2 = np.asarray(g2, dtype=float)
    if len(tau) == 0:
        return None
    idx = np.where(g2 >= float(level))[0]
    if len(idx) == 0:
        return None
    return float(tau[int(idx[0])])


def compute_g2_metrics(
    tau_centers: np.ndarray,
    g2: np.ndarray,
    *,
    k: int = 5,
    levels=(0.5, 0.9, 0.99),
) -> G2ScalarMetrics:
    tau_centers = np.asarray(tau_centers, dtype=float)
    g2 = np.asarray(g2, dtype=float)
    if len(tau_centers) != len(g2):
        raise ValueError("tau_centers and g2 length mismatch")
    if len(g2) < 1:
        raise ValueError("empty g2")

    kk = int(max(1, min(int(k), len(g2))))
    g2_first = float(g2[0])
    g2_min_k = float(np.min(g2[:kk]))

    l0, l1, l2 = levels
    t50 = tau_cross(tau_centers, g2, l0)
    t90 = tau_cross(tau_centers, g2, l1)
    t99 = tau_cross(tau_centers, g2, l2)

    return G2ScalarMetrics(
        g2_first_bin=g2_first,
        g2_min_first_k=g2_min_k,
        k=kk,
        tau_cross_50=t50,
        tau_cross_90=t90,
        tau_cross_99=t99,
    )


def metrics_dict(m: G2ScalarMetrics) -> Dict[str, float]:
    """
    JSON-friendly dict. Nones become NaN for easy numeric handling.
    """
    def nn(x):
        return float("nan") if x is None else float(x)

    return {
        "g2_first_bin": float(m.g2_first_bin),
        f"g2_min_first_{m.k}": float(m.g2_min_first_k),
        "tau_cross_50": nn(m.tau_cross_50),
        "tau_cross_90": nn(m.tau_cross_90),
        "tau_cross_99": nn(m.tau_cross_99),
    }


if __name__ == "__main__":
    # Minimal self-test (not a full unit test)
    tau = np.linspace(0.0, 1.0, 11)
    g2 = np.array([0.0, 0.1, 0.2, 0.55, 0.7, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0])
    m = compute_g2_metrics(tau, g2, k=4)
    print(metrics_dict(m))