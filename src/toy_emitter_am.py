# src/toy_emitter_am.py
"""
toy_emitter_am.py

"AM sideband toy" harness: clean spectral structure + antibunching-compatible events.

Purpose:
- Produce a *clean* carrier line at ω0 plus symmetric sidebands at ω0 ± Ω_mod
  under strong drive, via amplitude modulation (AM) of a dipole proxy.
- Preserve a plausible connection to antibunching by coupling emission events
  to an amplitude reservoir A(t) that depletes on emission and recovers under drive.

This is NOT a claim of quantum Mollow physics.
It is a controlled signal-model harness to support the "multi-signature package":
- correlation signature: event stream shows suppression near τ=0
- spectral signature: dipole proxy shows carrier + sidebands with knob dependence

State:
- phi(t): carrier phase, rotates at omega0
- A(t):  envelope amplitude in [0, 1], recovers toward 1 under drive
- mode:  BUILD/READY/DISCHARGE (optional gating consistent with earlier toy)

Dipole proxy:
  d(t) = A(t) * (1 + m*cos(2πΩ_mod t)) * cos(phi(t))

Where:
- m is modulation depth (0..1)
- Ω_mod is drive-dependent modulation frequency (Hz)

Events:
- Emission hazard increases with "readiness" (A near 1).
- An event depletes A by a factor (or to 0), then A recovers with time constant tau_recover.
- During discharge hold time tau_hold, emission is forbidden.

This gives you:
- event antibunching controlled by tau_hold + tau_recover
- PSD controlled by omega0 + Omega_mod
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List

import numpy as np


@dataclass
class AMParams:
    # Carrier oscillator
    omega0_hz: float = 5_000.0

    # Drive / modulation
    Omega_mod_hz: float = 1_000.0
    mod_depth: float = 0.6  # 0..1

    # Emission / recovery dynamics
    gamma0_hz: float = 2_000.0     # base hazard scale
    gamma_pow: float = 6.0         # hazard sharpness vs readiness (A^gamma_pow)
    A_reset: float = 0.05          # post-emission amplitude
    tau_recover_s: float = 3e-4    # recovery time constant toward 1
    tau_hold_s: float = 1.5e-4     # discharge hold: forbids emission immediately after event

    # Simulation
    dt_s: float = 1e-6
    t_max_s: float = 3.0
    seed: int = 1234

    # Background events (optional)
    background_rate_hz: float = 0.0

    # Recording
    record_dipole: bool = True
    dipole_decim: int = 10  # record every N steps


@dataclass
class AMRunResult:
    events: np.ndarray
    events_signal: np.ndarray
    events_background: np.ndarray

    t_dipole: Optional[np.ndarray]
    dipole: Optional[np.ndarray]

    # quick stats
    n_steps: int


class AMEmitter:
    """
    AM sideband toy emitter.
    """

    def __init__(self, p: AMParams, rng: Optional[np.random.Generator] = None):
        self.p = p
        self.rng = rng or np.random.default_rng(p.seed)

        if self.p.omega0_hz <= 0:
            raise ValueError("omega0_hz must be > 0")
        if self.p.Omega_mod_hz < 0:
            raise ValueError("Omega_mod_hz must be >= 0")
        if not (0.0 <= self.p.mod_depth <= 1.0):
            raise ValueError("mod_depth must be in [0,1]")
        if self.p.gamma0_hz < 0:
            raise ValueError("gamma0_hz must be >= 0")
        if self.p.gamma_pow <= 0:
            raise ValueError("gamma_pow must be > 0")
        if not (0.0 <= self.p.A_reset <= 1.0):
            raise ValueError("A_reset must be in [0,1]")
        if self.p.tau_recover_s <= 0:
            raise ValueError("tau_recover_s must be > 0")
        if self.p.tau_hold_s < 0:
            raise ValueError("tau_hold_s must be >= 0")
        if self.p.dt_s <= 0 or self.p.t_max_s <= self.p.dt_s:
            raise ValueError("invalid dt/t_max")
        if self.p.background_rate_hz < 0:
            raise ValueError("background_rate_hz must be >= 0")
        if int(self.p.dipole_decim) < 1:
            raise ValueError("dipole_decim must be >= 1")

        self.reset()

    def reset(self):
        self.t = 0.0
        self.phi = 0.0         # carrier phase (rad)
        self.A = 1.0           # envelope amplitude
        self.hold_left = 0.0   # time left where emission forbidden

    def run(self) -> AMRunResult:
        dt = self.p.dt_s
        n_steps = int(np.floor(self.p.t_max_s / dt))

        events_signal: List[float] = []
        events_bg: List[float] = []

        bg_p = self.p.background_rate_hz * dt

        rec = bool(self.p.record_dipole)
        dec = int(self.p.dipole_decim)
        t_d: List[float] = []
        d_d: List[float] = []

        omega0 = 2.0 * np.pi * self.p.omega0_hz
        Om = 2.0 * np.pi * self.p.Omega_mod_hz
        m = float(self.p.mod_depth)

        for step in range(n_steps):
            # Background events
            if bg_p > 0 and self.rng.random() < bg_p:
                events_bg.append(self.t)

            # Update phases
            self.phi += omega0 * dt
            # keep bounded for numeric stability
            if self.phi > 1e6:
                self.phi = np.fmod(self.phi, 2.0 * np.pi)

            # Recovery dynamics for A(t): dA/dt = (1-A)/tau
            self.A += (1.0 - self.A) * (dt / self.p.tau_recover_s)
            self.A = max(0.0, min(1.0, self.A))

            # Hold countdown
            if self.hold_left > 0.0:
                self.hold_left -= dt
                if self.hold_left < 0.0:
                    self.hold_left = 0.0

            # Record dipole proxy
            if rec and (step % dec == 0):
                am = (1.0 + m * np.cos(Om * self.t)) if self.p.Omega_mod_hz > 0 else 1.0
                d = self.A * am * np.cos(self.phi)
                t_d.append(self.t)
                d_d.append(float(d))

            # Emission hazard (signal) if not holding
            if self.hold_left <= 0.0 and self.p.gamma0_hz > 0:
                # readiness based on A
                readiness = float(self.A) ** float(self.p.gamma_pow)
                p_emit = (self.p.gamma0_hz * readiness) * dt
                if p_emit > 0 and self.rng.random() < p_emit:
                    events_signal.append(self.t)
                    # discharge: reset A and impose hold
                    self.A = float(self.p.A_reset)
                    self.hold_left = float(self.p.tau_hold_s)

            self.t += dt

        ev_sig = np.array(events_signal, dtype=float)
        ev_bg = np.array(events_bg, dtype=float)
        events = (
            np.sort(np.concatenate([ev_sig, ev_bg]))
            if (len(ev_sig) or len(ev_bg))
            else np.array([], dtype=float)
        )

        if rec:
            t_dip = np.array(t_d, dtype=float)
            dip = np.array(d_d, dtype=float)
        else:
            t_dip = None
            dip = None

        return AMRunResult(
            events=events,
            events_signal=ev_sig,
            events_background=ev_bg,
            t_dipole=t_dip,
            dipole=dip,
            n_steps=n_steps,
        )