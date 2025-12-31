# src/toy_engine_psiwinding.py
"""
toy_engine_psiwinding.py

A harness-level engine that generates a ψ(t) time series with alternating
"build" (0->1) and "unwind" (1->0) topology episodes. Winding is computed
from ψ (not tracked), and events are extracted later via event_mapping.py.

This is the minimal bridge away from explicit refractory scheduling:
- There is no "hold timer" that forbids emission.
- Suppression emerges because winding must (re)form before an unwind event can occur.

You can control recovery-like behavior via:
- build_rate (how quickly lam ramps during build)
- unwind_rate (how quickly lam ramps during unwind)
- relax_steps / relax_alpha (how quickly topology stabilizes per step)

Outputs:
- t array
- psi_series array (T,N,N)
- n_series array (T,) computed from ψ each step
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src.psi_proxy import (
    Grid2D,
    make_grid,
    build_unwind_step,
    compute_winding,
    relax_phase_only,
    make_vortex_field_at
)


@dataclass
class PsiWindingParams:
    size: int = 96
    dt_s: float = 1e-5
    t_max_s: float = 0.20

    # ψ field controls
    core_sigma: float = 0.08
    noise_sigma: float = 0.001
    relax_steps: int = 3
    relax_alpha: float = 0.15
    contour_radius: float = 0.35

    center_speed: float = 1.2  # coordinate units per second
    center_margin: float = 0.06  # how far beyond contour boundary counts as "outside"

    # build/unwind ramps
    build_rate: float = 1.5   # lam increases by build_rate*dt each step during build
    unwind_rate: float = 2.0  # lam increases by unwind_rate*dt each step during unwind

    # optional: add a weak phase offset drift (kept 0 by default)
    phase_offset_hz: float = 0.0


@dataclass
class PsiWindingRun:
    grid: Grid2D
    t: np.ndarray                 # (T,)
    psi_series: np.ndarray         # (T,N,N) complex
    n_series: np.ndarray           # (T,) int (rounded winding)
    n_raw: np.ndarray              # (T,) float (raw winding estimate)
    lam_series: np.ndarray         # (T,) float
    mode_series: np.ndarray        # (T,) int 0=build,1=unwind


def run_psiwinding(p: PsiWindingParams, *, seed: int = 0) -> PsiWindingRun:
    """
    Generate a ψ(t) series whose winding toggles 0↔1 by *moving a single vortex center*
    across the winding contour boundary (instead of mixing fields, which can cancel topology).

    State/knobs:
      - p.center_speed controls how fast the vortex moves (recovery-like knob).
      - p.contour_radius defines the winding measurement contour.
      - p.center_margin and an extra offset define what "outside" means (guaranteed n=0).
      - n(t) is computed from ψ(t) each step; no n is imposed.
      - lam_series records the vortex x-position (diagnostic), not a mixing λ.

    Requirements:
      - src.psi_proxy must expose make_vortex_field_at() and relax_phase_only().
        If not present yet, add them (see prior patch).
      - imports needed in this module:
          from src.psi_proxy import make_vortex_field_at, relax_phase_only
    """
    if p.dt_s <= 0 or p.t_max_s <= 0:
        raise ValueError("dt_s and t_max_s must be > 0")
    steps = int(np.floor(p.t_max_s / p.dt_s))
    steps = max(10, steps)

    rng = np.random.default_rng(seed)
    grid = make_grid(p.size)

    t = np.arange(steps, dtype=float) * float(p.dt_s)
    psi_series = np.zeros((steps, p.size, p.size), dtype=np.complex128)
    n_raw = np.zeros(steps, dtype=float)
    n_int = np.zeros(steps, dtype=int)
    lam_series = np.zeros(steps, dtype=float)   # repurposed: vortex x-position
    mode_series = np.zeros(steps, dtype=int)    # 0=inward (build), 1=outward (unwind)

    # ---- motion path: move vortex along x through the origin ----
    # We define an "inside" point at x_in=0, and an "outside" point well beyond the contour.
    # For stability we push outside by an extra fixed amount so small noise won't flip winding.
    x_in = 0.0
    extra_out = 0.10
    # These two params should exist on PsiWindingParams; if not, you can hardcode safely:
    # center_speed ~ 1.2  (units/s), center_margin ~ 0.06
    center_speed = float(getattr(p, "center_speed", 1.2))
    center_margin = float(getattr(p, "center_margin", 0.06))

    x_out = float(p.contour_radius + center_margin + extra_out)
    x = x_out

    # Mode: 0 = move inward toward x_in, 1 = move outward toward x_out
    mode = 0

    for k in range(steps):
        phase_offset = 2.0 * np.pi * float(p.phase_offset_hz) * t[k]

        # Update position
        dx = center_speed * float(p.dt_s)
        if mode == 0:
            x = max(x_in, x - dx)
        else:
            x = min(x_out, x + dx)

        # Generate ψ with a vortex centered at (x, 0)
        psi = make_vortex_field_at(
            grid,
            n_wind=1,
            center=(x, 0.0),
            core_sigma=p.core_sigma,
            noise_sigma=p.noise_sigma,
            rng=rng,
            phase_offset=phase_offset,
        )

        # Optional relaxation: smooth noise without changing topology
        rs = int(p.relax_steps)
        if rs < 0:
            raise ValueError("relax_steps must be >= 0")
        for _ in range(rs):
            psi = relax_phase_only(psi, grid, core_sigma=p.core_sigma, alpha=p.relax_alpha)

        psi_series[k] = psi
        lam_series[k] = x
        mode_series[k] = mode

        w = compute_winding(psi, grid, radius=p.contour_radius)
        n_raw[k] = float(w)
        n_int[k] = int(np.round(w))

        # Switch direction at endpoints
        if mode == 0 and x <= x_in + 1e-12:
            mode = 1
        elif mode == 1 and x >= x_out - 1e-12:
            mode = 0

    return PsiWindingRun(
        grid=grid,
        t=t,
        psi_series=psi_series,
        n_series=n_int,
        n_raw=n_raw,
        lam_series=lam_series,
        mode_series=mode_series,
    )