#!/usr/bin/env python3
# scripts/toy_spectrum_demo_am.py
"""
AM sideband toy demo.

Runs weak vs strong modulation frequency and shows that PSD has:
- carrier at omega0
- sidebands at omega0 ± Omega_mod

Also writes results JSON.

Usage:
  PYTHONPATH=. python scripts/toy_spectrum_demo_am.py
  PYTHONPATH=. python scripts/toy_spectrum_demo_am.py --t-max 4.0 --decim 5
"""

import argparse
import json
import os
from dataclasses import asdict
from typing import Dict, Any, List, Tuple

import numpy as np

from src.toy_emitter_am import AMEmitter, AMParams


def compute_psd_fft(t: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(t) < 32:
        raise ValueError("need more samples")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("bad dt")
    if not np.allclose(np.diff(t), dt, rtol=1e-3, atol=1e-12):
        raise ValueError("t must be uniform-ish")

    x0 = x - np.mean(x)
    w = np.hanning(len(x0))
    X = np.fft.rfft(x0 * w)
    f = np.fft.rfftfreq(len(x0), d=dt)
    psd = (np.abs(X) ** 2)
    return f, psd


def pick_peak_near(f: np.ndarray, psd: np.ndarray, f0: float, window_hz: float) -> Dict[str, float]:
    f = np.asarray(f, dtype=float)
    psd = np.asarray(psd, dtype=float)
    mask = (f >= (f0 - window_hz)) & (f <= (f0 + window_hz))
    if not np.any(mask):
        return {"f_hz": float("nan"), "psd": 0.0}
    idx = np.argmax(psd[mask])
    ff = f[mask][idx]
    pp = psd[mask][idx]
    return {"f_hz": float(ff), "psd": float(pp)}


def run_case(tag: str, p: AMParams) -> Dict[str, Any]:
    em = AMEmitter(p)
    res = em.run()
    if res.t_dipole is None or res.dipole is None:
        raise RuntimeError("no dipole recorded")

    f, psd = compute_psd_fft(res.t_dipole, res.dipole)

    # expected locations
    f0 = float(p.omega0_hz)
    Om = float(p.Omega_mod_hz)

    # window based on resolution
    dt = float(np.median(np.diff(res.t_dipole)))
    T = float(res.t_dipole[-1] - res.t_dipole[0])
    df = 1.0 / max(1e-12, T)
    win = max(5.0 * df, 10.0)

    carrier = pick_peak_near(f, psd, f0, window_hz=win)
    sb_p = pick_peak_near(f, psd, f0 + Om, window_hz=win)
    sb_m = pick_peak_near(f, psd, max(0.0, f0 - Om), window_hz=win)

    return {
        "tag": tag,
        "params": asdict(p),
        "n_events_signal": int(len(res.events_signal)),
        "n_events_total": int(len(res.events)),
        "psd_peaks": {
            "df_hz": float(df),
            "window_hz": float(win),
            "carrier": carrier,
            "sideband_plus": sb_p,
            "sideband_minus": sb_m,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-max", type=float, default=3.0)
    ap.add_argument("--dt", type=float, default=1e-6)
    ap.add_argument("--decim", type=int, default=10)
    ap.add_argument("--omega0", type=float, default=5000.0)
    ap.add_argument("--m", type=float, default=0.6)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    # Two cases: weak vs strong modulation
    weak = AMParams(
        omega0_hz=args.omega0,
        Omega_mod_hz=300.0,
        mod_depth=args.m,
        dt_s=args.dt,
        t_max_s=args.t_max,
        dipole_decim=args.decim,
    )
    strong = AMParams(
        omega0_hz=args.omega0,
        Omega_mod_hz=1200.0,
        mod_depth=args.m,
        dt_s=args.dt,
        t_max_s=args.t_max,
        dipole_decim=args.decim,
    )

    cases = [("weak_mod", weak), ("strong_mod", strong)]
    outs: List[Dict[str, Any]] = []

    print("=== toy spectrum demo (AM sideband toy) ===")
    for tag, p in cases:
        out = run_case(tag, p)
        pk = out["psd_peaks"]
        c = pk["carrier"]["f_hz"]
        p1 = pk["sideband_plus"]["f_hz"]
        m1 = pk["sideband_minus"]["f_hz"]
        print(f"{tag:10s} carrier={c:.2f} Hz  +sb={p1:.2f} Hz  -sb={m1:.2f} Hz  (Om={p.Omega_mod_hz:.2f} Hz)")
        outs.append(out)

    out_path = "results/toy_spectrum_demo_am.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cases": outs}, f, indent=2)
    print(f"\nWrote: {out_path}")

    print("\nSuccess criterion (harness-level):")
    print("- sidebands appear near carrier ± Omega_mod, and track Omega_mod when changed.")
    raise SystemExit(0)


if __name__ == "__main__":
    main()