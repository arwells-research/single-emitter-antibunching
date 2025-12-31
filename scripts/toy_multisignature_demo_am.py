#!/usr/bin/env python3
# scripts/toy_multisignature_demo_am.py
"""
Multi-signature harness demo (AM sideband toy):
- Correlation signature: antibunching in g^(2)(tau) from event stream
- Spectral signature: carrier + sidebands in PSD from dipole proxy

UPDATED: prints additional crisp g2 metrics:
- g2_first_bin
- g2_min_first_k
- tau_cross_50 (half recovery)
- tau_cross_90 (near-full recovery)

Outputs:
- results/toy_multisignature_demo_am.json
"""

import argparse
import json
import os
from dataclasses import asdict
from typing import Dict, Any, List, Tuple

import numpy as np

from src.g2 import estimate_g2
from src.toy_emitter_am import AMEmitter, AMParams
from scripts.g2_metrics import compute_g2_metrics, metrics_dict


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


def summarize_g2(tau: np.ndarray, g2: np.ndarray, *, near_tau: float) -> Dict[str, float]:
    tau = np.asarray(tau, dtype=float)
    g2 = np.asarray(g2, dtype=float)

    near = tau <= near_tau
    if not np.any(near):
        near = np.zeros_like(tau, dtype=bool)
        near[0] = True

    n = len(tau)
    mid0 = int(0.40 * n)
    mid1 = int(0.60 * n)

    return {
        "near_tau": float(near_tau),
        "g2_near_mean": float(np.mean(g2[near])),
        "g2_near_min": float(np.min(g2[near])),
        "g2_mid_mean": float(np.mean(g2[mid0:mid1])),
        "g2_mid_std": float(np.std(g2[mid0:mid1])),
        "g2_min": float(np.min(g2)),
        "g2_max": float(np.max(g2)),
    }


def analyze_case(tag: str, p: AMParams, *, tau_max: float, nbins: int) -> Dict[str, Any]:
    em = AMEmitter(p)
    res = em.run()

    # g2
    if len(res.events) < 30:
        raise RuntimeError(f"{tag}: too few events for g2 ({len(res.events)})")
    g2 = estimate_g2(res.events, tau_max=tau_max, nbins=nbins)

    near_tau = max(5.0 * p.dt_s, 1.1 * (p.tau_hold_s + 0.5 * p.tau_recover_s))
    g2sum = summarize_g2(g2.tau_centers, g2.g2, near_tau=near_tau)

    # Crisp scalar metrics
    scal = compute_g2_metrics(g2.tau_centers, g2.g2, k=5)
    scal_d = metrics_dict(scal)

    # PSD peaks
    if res.t_dipole is None or res.dipole is None:
        raise RuntimeError(f"{tag}: dipole not recorded")
    f, psd = compute_psd_fft(res.t_dipole, res.dipole)

    T = float(res.t_dipole[-1] - res.t_dipole[0])
    df = 1.0 / max(1e-12, T)
    win = max(5.0 * df, 10.0)

    f0 = float(p.omega0_hz)
    Om = float(p.Omega_mod_hz)
    carrier = pick_peak_near(f, psd, f0, window_hz=win)
    sb_p = pick_peak_near(f, psd, f0 + Om, window_hz=win)
    sb_m = pick_peak_near(f, psd, max(0.0, f0 - Om), window_hz=win)

    return {
        "tag": tag,
        "params": asdict(p),
        "counts": {
            "n_events_total": int(len(res.events)),
            "n_events_signal": int(len(res.events_signal)),
            "n_events_background": int(len(res.events_background)),
            "n_dipole_samples": int(len(res.dipole)),
        },
        "g2": {
            "tau_centers": g2.tau_centers.tolist(),
            "g2": g2.g2.tolist(),
            "counts": g2.counts.tolist(),
            "summary": g2sum,
            "metrics": scal_d,
        },
        "psd": {
            "df_hz": float(df),
            "window_hz": float(win),
            "expected": {
                "carrier_hz": f0,
                "sideband_plus_hz": f0 + Om,
                "sideband_minus_hz": max(0.0, f0 - Om),
            },
            "peaks": {
                "carrier": carrier,
                "sideband_plus": sb_p,
                "sideband_minus": sb_m,
            },
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-max", type=float, default=3.0)
    ap.add_argument("--dt", type=float, default=1e-6)
    ap.add_argument("--decim", type=int, default=10)
    ap.add_argument("--tau-max", type=float, default=0.01)
    ap.add_argument("--nbins", type=int, default=200)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    omega0 = 5000.0
    Omega_mod = 800.0
    m = 0.6

    base = AMParams(
        omega0_hz=omega0,
        Omega_mod_hz=Omega_mod,
        mod_depth=m,
        dt_s=args.dt,
        t_max_s=args.t_max,
        dipole_decim=args.decim,
        gamma0_hz=2500.0,
        gamma_pow=6.0,
        A_reset=0.05,
        tau_recover_s=3e-4,
        tau_hold_s=1.5e-4,
        background_rate_hz=0.0,
    )

    fast_rec = AMParams(**{**asdict(base), "tau_recover_s": 1.2e-4})
    bg = AMParams(**{**asdict(base), "background_rate_hz": 2500.0})

    cases = [("baseline", base), ("fast_recover", fast_rec), ("background", bg)]

    outs: List[Dict[str, Any]] = []

    print("=== toy multisignature demo (AM) ===")
    for tag, p in cases:
        out = analyze_case(tag, p, tau_max=args.tau_max, nbins=args.nbins)
        g2s = out["g2"]["summary"]
        g2m = out["g2"]["metrics"]
        pk = out["psd"]["peaks"]
        exp = out["psd"]["expected"]

        print(
            f"{tag:12s} "
            f"g2_near_mean={g2s['g2_near_mean']:.3f} mid={g2s['g2_mid_mean']:.3f} "
            f"g2_first={g2m['g2_first_bin']:.3f} g2_min5={g2m['g2_min_first_5']:.3f} "
            f"t50={g2m['tau_cross_50']:.6f} t90={g2m['tau_cross_90']:.6f} "
            f"carrier={pk['carrier']['f_hz']:.2f} (exp {exp['carrier_hz']:.2f}) "
            f"+sb={pk['sideband_plus']['f_hz']:.2f} (exp {exp['sideband_plus_hz']:.2f}) "
            f"-sb={pk['sideband_minus']['f_hz']:.2f} (exp {exp['sideband_minus_hz']:.2f})"
        )
        outs.append(out)

    out_path = "results/toy_multisignature_demo_am.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cases": outs}, f, indent=2)

    print(f"\nWrote: {out_path}")
    raise SystemExit(0)


if __name__ == "__main__":
    main()