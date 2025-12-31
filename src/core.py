# src/core.py
"""
core.py

Utilities for defining and analyzing an "emitter core" region in a complex field ψ(x).

Goal:
- Provide an operational, DFT-compatible notion of a localized excitation core.
- Enable objective tests like: "single core" vs "split into multiple cores".

We avoid hard-coding physics. We compute generic geometric proxies from ψ:
- phase gradient magnitude |∇θ| (high where winding is concentrated)
- amplitude gradient magnitude |∇|ψ||
- combined "core energy proxy" (weighted sum)

Core segmentation:
- threshold on proxy
- 4-connected component labeling
- component metrics: area, centroid, effective radius, bounding box

This is a TEST HARNESS tool, not the DFT dynamics themselves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np


@dataclass
class ComponentStats:
    label: int
    area: int
    centroid_xy: Tuple[float, float]  # (x, y) in index space
    bbox: Tuple[int, int, int, int]   # (xmin, xmax, ymin, ymax) inclusive
    r_eff: float                      # effective radius in index units


@dataclass
class CoreAnalysis:
    proxy_name: str
    threshold: float
    n_components: int
    components: List[ComponentStats]
    proxy_max: float
    proxy_mean: float


def extract_phase(psi: np.ndarray) -> np.ndarray:
    if not np.iscomplexobj(psi):
        raise ValueError("psi must be complex")
    return np.angle(psi)


def phase_gradient_magnitude(theta: np.ndarray) -> np.ndarray:
    """
    Compute |∇θ| using central differences on wrapped phase.
    For robustness, we compute phase differences using complex exp(iθ).
    """
    # Convert to unit phasor
    z = np.exp(1j * theta)

    # Differences in complex plane, then convert to phase difference
    # dx: z[i+1]-z[i-1] proxy; we use angle(z[i+1]*conj(z[i-1])) / 2
    z_up = np.roll(z, -1, axis=0)
    z_dn = np.roll(z, +1, axis=0)
    z_lf = np.roll(z, -1, axis=1)
    z_rt = np.roll(z, +1, axis=1)

    dtheta_dx = 0.5 * np.angle(z_up * np.conj(z_dn))
    dtheta_dy = 0.5 * np.angle(z_lf * np.conj(z_rt))

    g = np.sqrt(dtheta_dx * dtheta_dx + dtheta_dy * dtheta_dy)

    # keep boundaries "quiet" to avoid wrap artifacts at edges
    g[0, :] = 0.0
    g[-1, :] = 0.0
    g[:, 0] = 0.0
    g[:, -1] = 0.0
    return g


def amplitude_gradient_magnitude(psi: np.ndarray) -> np.ndarray:
    a = np.abs(psi)
    ax_up = np.roll(a, -1, axis=0)
    ax_dn = np.roll(a, +1, axis=0)
    ay_lf = np.roll(a, -1, axis=1)
    ay_rt = np.roll(a, +1, axis=1)

    da_dx = 0.5 * (ax_up - ax_dn)
    da_dy = 0.5 * (ay_lf - ay_rt)
    g = np.sqrt(da_dx * da_dx + da_dy * da_dy)

    g[0, :] = 0.0
    g[-1, :] = 0.0
    g[:, 0] = 0.0
    g[:, -1] = 0.0
    return g


def core_proxy(
    psi: np.ndarray,
    *,
    mode: str = "phase_grad",
    w_phase: float = 1.0,
    w_amp: float = 0.25,
) -> Tuple[str, np.ndarray]:
    """
    Compute a scalar proxy field for "core intensity".

    mode:
      - "phase_grad": |∇θ|
      - "amp_grad":   |∇|ψ||
      - "combo":      w_phase*|∇θ| + w_amp*|∇|ψ||

    Returns: (name, proxy)
    """
    theta = extract_phase(psi)
    pg = phase_gradient_magnitude(theta)
    if mode == "phase_grad":
        return "phase_grad", pg
    ag = amplitude_gradient_magnitude(psi)
    if mode == "amp_grad":
        return "amp_grad", ag
    if mode == "combo":
        return "combo", (w_phase * pg + w_amp * ag)
    raise ValueError(f"unknown proxy mode: {mode}")


def _label_components_4conn(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Simple 4-connected component labeling for boolean mask.
    Returns (labels, n_labels). labels==0 means background.
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0

    # BFS stack
    for i in range(h):
        for j in range(w):
            if not mask[i, j] or labels[i, j] != 0:
                continue
            cur += 1
            stack = [(i, j)]
            labels[i, j] = cur
            while stack:
                x, y = stack.pop()
                # 4-neighbors
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < h and 0 <= ny < w:
                        if mask[nx, ny] and labels[nx, ny] == 0:
                            labels[nx, ny] = cur
                            stack.append((nx, ny))

    return labels, cur


def analyze_core(
    psi: np.ndarray,
    *,
    proxy_mode: str = "phase_grad",
    threshold: Optional[float] = None,
    threshold_frac_of_max: float = 0.35,
    min_area: int = 8,
) -> CoreAnalysis:
    """
    Analyze core components from a proxy field.

    If threshold is None, use threshold = threshold_frac_of_max * max(proxy).

    min_area filters tiny speckles.
    """
    name, proxy = core_proxy(psi, mode=proxy_mode)

    pmax = float(np.max(proxy))
    pmean = float(np.mean(proxy))
    if threshold is None:
        if pmax <= 0:
            thr = 0.0
        else:
            thr = float(threshold_frac_of_max) * pmax
    else:
        thr = float(threshold)

    mask = proxy >= thr
    labels, nlab = _label_components_4conn(mask)

    comps: List[ComponentStats] = []
    for lab in range(1, nlab + 1):
        ys, xs = np.where(labels == lab)
        area = int(len(xs))
        if area < int(min_area):
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        cx = float(xs.mean())
        cy = float(ys.mean())
        # effective radius ~ sqrt(area/pi)
        r_eff = float(np.sqrt(area / np.pi))
        comps.append(
            ComponentStats(
                label=lab,
                area=area,
                centroid_xy=(cx, cy),
                bbox=(x0, x1, y0, y1),
                r_eff=r_eff,
            )
        )

    # Recompute n_components after filtering
    n_components = len(comps)

    # Sort by area descending
    comps.sort(key=lambda c: c.area, reverse=True)

    return CoreAnalysis(
        proxy_name=name,
        threshold=thr,
        n_components=n_components,
        components=comps,
        proxy_max=pmax,
        proxy_mean=pmean,
    )


def compress_core_envelope(
    psi: np.ndarray,
    *,
    beta: float,
    center: Optional[Tuple[float, float]] = None,
    power: float = 2.0,
) -> np.ndarray:
    """
    Apply an artificial "core compression" envelope to concentrate excitation
    near a center point.

    This is a stress operator, not physical evolution.

    envelope(r) = exp( -beta * (r/r0)^power ), with r0 normalized to grid half-width.

    beta:
      0 => no compression
      higher => stronger compression

    center:
      if None, use grid center.

    power:
      envelope sharpness.

    Returns new ψ = envelope * ψ (phase preserved).
    """
    if beta < 0:
        raise ValueError("beta must be >= 0")

    h, w = psi.shape
    cx = (h - 1) / 2.0
    cy = (w - 1) / 2.0
    if center is not None:
        cx, cy = float(center[0]), float(center[1])

    # normalized radius
    X = np.arange(h, dtype=float)[:, None]
    Y = np.arange(w, dtype=float)[None, :]
    dx = (X - cx) / max(1.0, (h / 2.0))
    dy = (Y - cy) / max(1.0, (w / 2.0))
    r = np.sqrt(dx * dx + dy * dy)

    env = np.exp(-float(beta) * (r ** float(power)))

    out = psi * env
    # keep boundaries stable
    out[0, :] = psi[0, :]
    out[-1, :] = psi[-1, :]
    out[:, 0] = psi[:, 0]
    out[:, -1] = psi[:, -1]
    return out