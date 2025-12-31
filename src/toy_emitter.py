# src/toy_emitter.py
"""
toy_emitter.py

Minimal Layer-1 toy dynamics to validate the antibunching pipeline under
Option A (Unwinding Exclusivity), without asserting an n<=1 ceiling.

Update: Optional "dipole proxy" output to support spectrum (Mollow-like) demos.

Dipole proxy choices:
- d(t) = cos(theta(t))        (simple phase-linked dipole)
- e(t) = d/dt cos(theta(t))   (radiative-ish proxy)
For now we output d(t) only; spectrum scripts can choose derivatives.

This is a TEST HARNESS tool, not DFT itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np


@dataclass
class ToyParams:
    omega_build_rad_s: float = 2.0 * np.pi * 2e3
    gamma_trigger_hz: float = 5e3
    tau_unwind_s: float = 2e-4
    dt_s: float = 1e-6
    t_max_s: float = 2.0
    jitter_theta_rad: float = 0.0
    background_rate_hz: float = 0.0

    # NEW: dipole proxy sampling
    record_dipole: bool = False
    dipole_decim: int = 50  # record every N steps to limit memory (>=1)


@dataclass
class ToyRunResult:
    events: np.ndarray
    events_signal: np.ndarray
    events_background: np.ndarray
    n_steps: int

    # Optional continuous outputs
    t_dipole: Optional[np.ndarray] = None
    dipole: Optional[np.ndarray] = None


class ToyEmitter:
    BUILD = 0
    READY = 1
    UNWIND = 2

    def __init__(self, params: ToyParams, rng: Optional[np.random.Generator] = None):
        self.p = params
        self.rng = rng or np.random.default_rng()

        if self.p.dt_s <= 0:
            raise ValueError("dt_s must be > 0")
        if self.p.t_max_s <= self.p.dt_s:
            raise ValueError("t_max_s too small")
        if self.p.omega_build_rad_s <= 0:
            raise ValueError("omega_build_rad_s must be > 0")
        if self.p.gamma_trigger_hz < 0:
            raise ValueError("gamma_trigger_hz must be >= 0")
        if self.p.tau_unwind_s <= 0:
            raise ValueError("tau_unwind_s must be > 0")
        if self.p.background_rate_hz < 0:
            raise ValueError("background_rate_hz must be >= 0")
        if int(self.p.dipole_decim) < 1:
            raise ValueError("dipole_decim must be >= 1")

        self.reset()

    def reset(self):
        self.state = self.BUILD
        self.theta = 0.0
        self.unwind_left_s = 0.0

    def run(self) -> ToyRunResult:
        dt = self.p.dt_s
        n_steps = int(np.floor(self.p.t_max_s / dt))

        t = 0.0

        events_signal: List[float] = []
        events_bg: List[float] = []

        bg_p = self.p.background_rate_hz * dt

        # Optional dipole recording
        rec = bool(self.p.record_dipole)
        dec = int(self.p.dipole_decim)
        t_d: List[float] = []
        d_d: List[float] = []

        for step in range(n_steps):
            # Background events
            if bg_p > 0 and self.rng.random() < bg_p:
                events_bg.append(t)

            # Record dipole proxy (before state update is fine; consistent sampling)
            if rec and (step % dec == 0):
                t_d.append(t)
                d_d.append(float(np.cos(self.theta)))

            if self.state == self.BUILD:
                dtheta = self.p.omega_build_rad_s * dt
                if self.p.jitter_theta_rad > 0:
                    dtheta += self.rng.normal(0.0, self.p.jitter_theta_rad)

                self.theta += dtheta

                if self.theta >= 2.0 * np.pi:
                    self.theta = 2.0 * np.pi
                    self.state = self.READY

            elif self.state == self.READY:
                p_trig = self.p.gamma_trigger_hz * dt
                if p_trig > 0 and self.rng.random() < p_trig:
                    events_signal.append(t)
                    self.state = self.UNWIND
                    self.unwind_left_s = self.p.tau_unwind_s

            elif self.state == self.UNWIND:
                self.unwind_left_s -= dt
                if self.unwind_left_s <= 0.0:
                    self.unwind_left_s = 0.0
                    self.theta = 0.0
                    self.state = self.BUILD
                else:
                    frac = self.unwind_left_s / self.p.tau_unwind_s
                    self.theta = 2.0 * np.pi * max(0.0, min(1.0, frac))
            else:
                raise RuntimeError("invalid state")

            t += dt

        events_signal_arr = np.array(events_signal, dtype=float)
        events_bg_arr = np.array(events_bg, dtype=float)
        events = (
            np.sort(np.concatenate([events_signal_arr, events_bg_arr]))
            if (len(events_signal_arr) or len(events_bg_arr))
            else np.array([], dtype=float)
        )

        if rec:
            t_dipole = np.array(t_d, dtype=float)
            dipole = np.array(d_d, dtype=float)
        else:
            t_dipole = None
            dipole = None

        return ToyRunResult(
            events=events,
            events_signal=events_signal_arr,
            events_background=events_bg_arr,
            n_steps=n_steps,
            t_dipole=t_dipole,
            dipole=dipole,
        )