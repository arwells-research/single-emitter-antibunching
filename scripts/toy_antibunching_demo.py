#!/usr/bin/env python3
# scripts/toy_antibunching_demo.py
"""
Toy antibunching demo (Option A: Unwinding Exclusivity).

What this does:
- Simulate ToyEmitter events under continuous drive (no detector dead time)
- Estimate g^(2)(tau)
- Run knob tests:
  1) Increase drive (omega_build) => faster recovery => narrower antibunching dip
  2) Add background counts => antibunching washes out toward 1

Outputs:
- results/toy_g2_demo.json  (numerical data)
- console summary of g2(near 0) vs mid-range

Usage:
  PYTHONPATH=. python scripts/toy_antibunching_demo.py
  PYTHONPATH=. python scripts/toy_antibunching_demo.py --t-max 3.0
"""

import argparse
import json
import os
from dataclasses import asdict
from typing import Dict, Any, List, Tuple

import numpy as np

from src.g2 import estimate_g2
from src.toy_emitter import ToyEmitter, ToyParams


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


def run_case(tag: str, p: ToyParams, seed: int, tau_max: float, nbins: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    em = ToyEmitter(p, rng=rng)
    res = em.run()

    if len(res.events) < 20:
        raise RuntimeError(f"{tag}: too few events ({len(res.events)})")

    g2 = estimate_g2(res.events, tau_max=tau_max, nbins=nbins)

    # near window: tied to unwind time (suppression should live around tau_unwind + build)
    near_tau = max(5.0 * p.dt_s, 1.2 * p.tau_unwind_s)

    summ = summarize_g2(g2.tau_centers, g2.g2, near_tau=near_tau)

    return {
        "tag": tag,
        "params": asdict(p),
        "seed": seed,
        "n_events_total": int(len(res.events)),
        "n_events_signal": int(len(res.events_signal)),
        "n_events_background": int(len(res.events_background)),
        "rate_hz_total_approx": float((len(res.events) - 1) / max(1e-12, (res.events[-1] - res.events[0]))),
        "g2": {
            "tau_centers": g2.tau_centers.tolist(),
            "g2": g2.g2.tolist(),
            "counts": g2.counts.tolist(),
            "summary": summ,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-max", type=float, default=2.0)
    ap.add_argument("--tau-max", type=float, default=0.01)
    ap.add_argument("--nbins", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    # Baseline
    base = ToyParams(
        omega_build_rad_s=2.0 * np.pi * 2e3,
        gamma_trigger_hz=5e3,
        tau_unwind_s=2e-4,
        dt_s=1e-6,
        t_max_s=args.t_max,
        jitter_theta_rad=0.0,
        background_rate_hz=0.0,
    )

    # Drive knob: faster build (narrower dip expected)
    fast_drive = ToyParams(**{**asdict(base), "omega_build_rad_s": 2.0 * np.pi * 6e3})

    # Background knob: add dark counts (washout toward 1 expected)
    bg = ToyParams(**{**asdict(base), "background_rate_hz": 2e3})

    cases = [
        ("baseline", base),
        ("fast_drive", fast_drive),
        ("background", bg),
    ]

    outputs: List[Dict[str, Any]] = []
    print("=== toy antibunching demo ===")
    for i, (tag, p) in enumerate(cases):
        out = run_case(tag, p, seed=args.seed + i, tau_max=args.tau_max, nbins=args.nbins)
        s = out["g2"]["summary"]
        print(
            f"{tag:10s}  N={out['n_events_total']:6d}  "
            f"g2_near_mean={s['g2_near_mean']:.3f}  g2_mid_mean={s['g2_mid_mean']:.3f}  "
            f"near_min={s['g2_near_min']:.3f}"
        )
        outputs.append(out)

    out_path = "results/toy_g2_demo.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cases": outputs}, f, indent=2)
    print(f"\nWrote: {out_path}")

    print("\nExpected qualitative outcomes:")
    print("- baseline: g2_near_mean < 1 (antibunching dip)")
    print("- fast_drive: dip exists but narrower/shallower (depends on tau_max window)")
    print("- background: dip washes upward toward 1 (non-ideal detection)")

    raise SystemExit(0)


if __name__ == "__main__":
    main()