#!/usr/bin/env python3
"""
ψ-winding spectrum harness for C5 (real PSD + peak picking).

This version is self-contained and uses src/psi_proxy.py directly.
It generates a ψ(t) sequence by driving the control parameter lam(t) sinusoidally.

Continuous observable for PSD:
  P_proxy(t) = mean(|ψ(t) - ψ(t-1)|^2)

This is a harness-level "radiation-like" proxy derived from ψ dynamics.
"""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from src import psi_proxy
from phase2.src.spectrum import compute_psd_and_peaks


def run_harness(config: Dict[str, Any]) -> Dict[str, Any]:
    f0 = float(config.get("f0_hz", 1.0))      # "carrier" concept (used for gating)
    Omega = float(config.get("Omega_hz", 0.1))
    dt = float(config.get("dt_s", 0.01))
    n = int(config.get("n_samples", 131072))

    method = str(config.get("psd_method", "welch"))
    nperseg = int(config.get("welch_nperseg", 8192))
    noverlap = int(config.get("welch_noverlap", 4096))
    peak_k = int(config.get("peak_k", 12))

    # ψ-grid + build/unwind settings (fixed defaults; can be promoted to config later)
    N = int(config.get("psi_grid_size", 64))
    core_sigma = float(config.get("psi_core_sigma", 0.08))
    relax_steps = int(config.get("psi_relax_steps", 3))
    relax_alpha = float(config.get("psi_relax_alpha", 0.15))
    noise_sigma = float(config.get("psi_noise_sigma", 0.0))

    rng = np.random.default_rng(int(config.get("seed", 0)))

    grid = psi_proxy.make_grid(N)

    # IMPORTANT: for C5 we keep direction fixed to avoid build/unwind switching artifacts
    direction = "build"

    # Drive lam(t) as small modulation around a bias (AM-like), rather than sweeping [0,1]
    lam0 = float(config.get("lam0", 0.85))    # bias toward n=1 topology
    m_lam = float(config.get("m_lam", 0.10))  # modulation depth
    lam0 = min(max(lam0, 0.0), 1.0)
    m_lam = min(max(m_lam, 0.0), 1.0)

    t = np.arange(n, dtype=float) * dt
    lam = lam0 + m_lam * np.cos(2.0 * np.pi * Omega * t)
    lam = np.clip(lam, 0.0, 1.0)

    # Coherent projection template (fixed)
    phi = psi_proxy.make_vortex_field(
        grid,
        n_wind=1,
        core_sigma=core_sigma,
        noise_sigma=0.0,
        rng=rng,
        phase_offset=0.0,
    )

    # Build a phase-coherent time series x(t) from ψ(t)
    # This preserves a carrier at f0 (via global phase rotation) with sidebands at f0±Omega.
    x = np.zeros(n, dtype=float)

    use_carrier_phase = bool(config.get("use_carrier_phase", True))
    for k in range(n):
        phase_offset = (2.0 * np.pi * f0 * t[k]) if use_carrier_phase else 0.0

        psi = psi_proxy.build_unwind_step(
            grid,
            lam=float(lam[k]),
            direction=direction,
            core_sigma=core_sigma,
            noise_sigma=noise_sigma,
            rng=rng,
            relax_steps=relax_steps,
            relax_alpha=relax_alpha,
            phase_offset=phase_offset,
        )

        s = np.vdot(phi, psi)      # coherent projection
        x[k] = float(np.real(s))   # linear readout retains carrier + sidebands

    psdres, peaks = compute_psd_and_peaks(
        x,
        dt,
        method=method,
        welch_nperseg=nperseg,
        welch_noverlap=noverlap,
        peak_k=peak_k,
        peak_fmin_hz=max(0.0, min(f0, f0 - Omega) * 0.5),
        peak_fmax_hz=(f0 + Omega) * 2.0,
        exclude_dc=True,
        detrend=True,
    )

    peaks_hz: List[float] = [float(f) for (f, _p) in peaks]

    return {
        "dt": dt,
        "n": n,
        "f0_hz": f0,
        "Omega_hz": Omega,
        "df_hz": float(psdres.df_hz),
        "peaks_hz": peaks_hz,
        "psd_meta": dict(psdres.meta),
        "debug": {
            "psi_grid_size": N,
            "direction": direction,
            "use_carrier_phase": use_carrier_phase,
            "lam0": lam0,
            "m_lam": m_lam,
            "npeaks": len(peaks_hz),
        },
    }