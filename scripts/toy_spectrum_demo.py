#!/usr/bin/env python3
# scripts/toy_spectrum_demo.py
"""
Toy spectrum demo: drive-dependent spectral structure from a dipole proxy.

This is a harness analogue for "Mollow-like" sidebands:
- We record d(t) = cos(theta(t))
- Compute PSD via FFT
- Extract top peaks and compare weak vs strong drive

We do NOT claim this is actual Mollow physics yet.
We use this to build the pipeline and to ensure we can produce:
- a stable central carrier frequency
- sidebands that move with drive strength (omega_build)

Outputs:
- results/toy_spectrum_demo.json

Usage:
  PYTHONPATH=. python scripts/toy_spectrum_demo.py
  PYTHONPATH=. python scripts/toy_spectrum_demo.py --t-max 4.0 --decim 20
"""

import argparse
import json
import os
from dataclasses import asdict
from typing import Dict, Any, List, Tuple

import numpy as np

from src.toy_emitter import ToyEmitter, ToyParams


def compute_psd_fft(t: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (freq_hz, psd) for a real-valued signal x(t) sampled uniformly.
    Uses rFFT and returns one-sided PSD (arbitrary units).
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    if t.ndim != 1 or x.ndim != 1 or len(t) != len(x) or len(t) < 16:
        raise ValueError("t and x must be 1D, same length, >=16")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("bad dt")
    if not np.allclose(np.diff(t), dt, rtol=1e-3, atol=1e-12):
        raise ValueError("t must be (approximately) uniform")

    # Detrend mean
    x0 = x - np.mean(x)

    # Hann window
    w = np.hanning(len(x0))
    xw = x0 * w

    # rFFT
    X = np.fft.rfft(xw)
    freqs = np.fft.rfftfreq(len(xw), d=dt)

    # PSD (window-corrected-ish; absolute scaling not important here)
    psd = (np.abs(X) ** 2)
    return freqs, psd


def top_peaks(freq: np.ndarray, psd: np.ndarray, *, k: int = 5, fmin: float = 1.0) -> List[Dict[str, float]]:
    """
    Crude peak picker:
    - ignores DC/very-low frequencies below fmin
    - finds local maxima
    - returns top-k by psd
    """
    freq = np.asarray(freq, dtype=float)
    psd = np.asarray(psd, dtype=float)

    mask = freq >= float(fmin)
    f = freq[mask]
    p = psd[mask]
    if len(f) < 5:
        return []

    # local maxima
    peaks = []
    for i in range(1, len(p) - 1):
        if p[i] > p[i - 1] and p[i] > p[i + 1]:
            peaks.append((f[i], p[i]))

    peaks.sort(key=lambda x: x[1], reverse=True)
    peaks = peaks[: int(k)]

    return [{"f_hz": float(a), "psd": float(b)} for a, b in peaks]


def run_case(tag: str, omega_build_rad_s: float, *, seed: int, t_max: float, dt: float, decim: int) -> Dict[str, Any]:
    p = ToyParams(
        omega_build_rad_s=omega_build_rad_s,
        gamma_trigger_hz=5e3,
        tau_unwind_s=2e-4,
        dt_s=dt,
        t_max_s=t_max,
        jitter_theta_rad=0.0,
        background_rate_hz=0.0,
        record_dipole=True,
        dipole_decim=decim,
    )
    rng = np.random.default_rng(seed)
    em = ToyEmitter(p, rng=rng)
    res = em.run()
    if res.t_dipole is None or res.dipole is None:
        raise RuntimeError("dipole not recorded")

    freq, psd = compute_psd_fft(res.t_dipole, res.dipole)
    peaks = top_peaks(freq, psd, k=7, fmin=5.0)

    # identify "carrier" as strongest peak
    carrier = peaks[0]["f_hz"] if peaks else None

    # compute sideband offsets for next peaks
    offsets = []
    if carrier is not None:
        for pk in peaks[1:]:
            offsets.append(float(pk["f_hz"] - carrier))

    return {
        "tag": tag,
        "params": asdict(p),
        "n_dipole_samples": int(len(res.dipole)),
        "events_signal": int(len(res.events_signal)),
        "psd": {
            "carrier_hz": carrier,
            "top_peaks": peaks,
            "offsets_from_carrier_hz": offsets,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-max", type=float, default=3.0)
    ap.add_argument("--dt", type=float, default=1e-6)
    ap.add_argument("--decim", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    # Weak vs strong drive
    weak = 2.0 * np.pi * 1e3
    strong = 2.0 * np.pi * 6e3

    cases = [
        ("weak_drive", weak, args.seed + 0),
        ("strong_drive", strong, args.seed + 1),
    ]

    outputs = []
    print("=== toy spectrum demo ===")
    for tag, om, sd in cases:
        out = run_case(tag, om, seed=sd, t_max=args.t_max, dt=args.dt, decim=args.decim)
        carrier = out["psd"]["carrier_hz"]
        print(f"{tag:12s} carrier={carrier:.2f} Hz  peaks={len(out['psd']['top_peaks'])}")
        if out["psd"]["offsets_from_carrier_hz"]:
            off = out["psd"]["offsets_from_carrier_hz"][:4]
            print("  offsets (Hz):", ", ".join([f"{x:+.2f}" for x in off]))
        outputs.append(out)

    out_path = "results/toy_spectrum_demo.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cases": outputs}, f, indent=2)

    print(f"\nWrote: {out_path}")
    print("\nInterpretation target:")
    print("- strong_drive should shift carrier and produce more pronounced side peaks / offsets tied to drive.")
    print("- if peaks look messy, increase t_max or reduce decim to improve frequency resolution.")

    raise SystemExit(0)


if __name__ == "__main__":
    main()