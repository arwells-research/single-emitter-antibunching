#!/usr/bin/env python3
"""
AM toy spectrum harness for C5 (real PSD + peak picking).

Generates a deterministic AM waveform with:
  s(t) = (1 + m*cos(2πΩ t)) * cos(2π f0 t)

Goal:
- PSD shows a carrier near f0
- symmetric sidebands near f0 ± Ω
- changing Ω moves sidebands

This harness is a control and should be very stable.
"""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from src.spectrum import compute_psd_and_peaks


def run_harness(config: Dict[str, Any]) -> Dict[str, Any]:
    f0 = float(config.get("f0_hz", 1.0))
    Omega = float(config.get("Omega_hz", 0.1))
    dt = float(config.get("dt_s", 0.01))
    n = int(config.get("n_samples", 131072))

    method = str(config.get("psd_method", "welch"))
    nperseg = int(config.get("welch_nperseg", 8192))
    noverlap = int(config.get("welch_noverlap", 4096))
    peak_k = int(config.get("peak_k", 12))

    # AM parameters (fixed; no tuning during a run)
    m = float(config.get("am_index", 0.5))  # modulation index
    if not (0.0 < m <= 1.0):
        m = 0.5

    t = np.arange(n, dtype=float) * dt
    x = (1.0 + m * np.cos(2.0 * np.pi * Omega * t)) * np.cos(2.0 * np.pi * f0 * t)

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
            "am_index": m,
            "npeaks": len(peaks_hz),
        },
    }
