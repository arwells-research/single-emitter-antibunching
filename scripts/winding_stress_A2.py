#!/usr/bin/env python3
"""
scripts/winding_stress_A2.py

Test Group A2 (Single-emitter ceiling stress harness).

Purpose:
- Create synthetic fields with n_wind=2 (double winding) and evaluate whether:
  (a) winding is robustly computable (numerics),
  (b) mild relaxation (smoothing) tends to preserve or destroy n=2.

This is NOT yet a proof of "n<=1 in DFT".
It is the required harness to later plug in actual DFT evolution.
For now it answers:
- Does our winding computation behave sanely for n=2?
- Are there numerical/contour pathologies?
- Does small regularization force ambiguous/integer failure?

Usage:
  PYTHONPATH=. python scripts/winding_stress_A2.py
  PYTHONPATH=. python scripts/winding_stress_A2.py --n 2 --noise 1e-3 --sizes 64,96,128
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import numpy as np

from src.topology import compute_n_exc, TopologyError


Index2D = Tuple[int, int]


@dataclass
class Cfg:
    n_wind: int
    sizes: List[int]
    noise: float
    n_contours: int
    contour_r0: float
    contour_r1: float
    relax_steps: int
    relax_alpha: float
    seed: int


def make_grid(size: int):
    xs = np.linspace(-1.0, 1.0, size, dtype=float)
    ys = np.linspace(-1.0, 1.0, size, dtype=float)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return X, Y


def synth_vortex_field(X, Y, n_wind: int, core_eps: float = 1e-3):
    phi = np.arctan2(Y, X)
    r = np.sqrt(X * X + Y * Y)
    amp = r + core_eps
    psi = amp * np.exp(1j * n_wind * phi)
    return psi


def add_complex_noise(psi: np.ndarray, sigma: float, rng: np.random.Generator):
    if sigma <= 0:
        return psi
    noise = sigma * (rng.standard_normal(psi.shape) + 1j * rng.standard_normal(psi.shape))
    return psi + noise


def make_square_contour_indices(size: int, radius_frac: float) -> List[Index2D]:
    c = size // 2
    r = int(round(radius_frac * (size // 2)))
    r = max(r, 2)
    if c - r < 1 or c + r >= size - 1:
        raise ValueError("Contour touches boundary; adjust radius_frac or size.")

    pts: List[Index2D] = []
    for i in range(c - r, c + r + 1):
        pts.append((i, c - r))
    for j in range(c - r + 1, c + r + 1):
        pts.append((c + r, j))
    for i in range(c + r - 1, c - r - 1, -1):
        pts.append((i, c + r))
    for j in range(c + r - 1, c - r, -1):
        pts.append((c - r, j))

    pts.append(pts[0])
    return pts


def relax_smooth(psi: np.ndarray, alpha: float) -> np.ndarray:
    """
    Very mild complex-field smoothing step:
      psi <- (1-alpha)*psi + alpha*neighbor_avg(psi)

    This is just a regularizer to test numerical stability of winding.
    It is NOT physical DFT evolution.
    """
    a = float(alpha)
    if not (0.0 <= a <= 0.5):
        raise ValueError("alpha should be small, recommended <= 0.2")

    # 4-neighbor average (no wrap)
    p = psi
    up = np.roll(p, -1, axis=0)
    dn = np.roll(p, +1, axis=0)
    lf = np.roll(p, -1, axis=1)
    rt = np.roll(p, +1, axis=1)
    neigh = 0.25 * (up + dn + lf + rt)

    # keep boundaries fixed to avoid creating artificial topology at edges
    out = (1.0 - a) * p + a * neigh
    out[0, :] = p[0, :]
    out[-1, :] = p[-1, :]
    out[:, 0] = p[:, 0]
    out[:, -1] = p[:, -1]
    return out


def compute_multi_contour(psi: np.ndarray, size: int, radii: List[float]) -> Dict[str, Any]:
    out = {"contours": []}
    for rf in radii:
        contour = make_square_contour_indices(size, rf)
        try:
            n = compute_n_exc(psi, contour)
            out["contours"].append({"rf": rf, "ok": True, "n_exc": int(n), "err": ""})
        except TopologyError as e:
            out["contours"].append({"rf": rf, "ok": False, "n_exc": None, "err": str(e)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", dest="n_wind", type=int, default=2)
    ap.add_argument("--sizes", type=str, default="64,96,128")
    ap.add_argument("--noise", type=float, default=1e-3)
    ap.add_argument("--n-contours", type=int, default=5)
    ap.add_argument("--r0", type=float, default=0.25)
    ap.add_argument("--r1", type=float, default=0.55)
    ap.add_argument("--relax-steps", type=int, default=25)
    ap.add_argument("--relax-alpha", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    radii = list(np.linspace(args.r0, args.r1, args.n_contours, dtype=float))

    cfg = Cfg(
        n_wind=args.n_wind,
        sizes=sizes,
        noise=args.noise,
        n_contours=args.n_contours,
        contour_r0=args.r0,
        contour_r1=args.r1,
        relax_steps=args.relax_steps,
        relax_alpha=args.relax_alpha,
        seed=args.seed,
    )

    rng = np.random.default_rng(cfg.seed)

    report: Dict[str, Any] = {"config": cfg.__dict__, "cases": []}

    for sz in cfg.sizes:
        X, Y = make_grid(sz)
        psi0 = synth_vortex_field(X, Y, n_wind=cfg.n_wind)
        psi0 = add_complex_noise(psi0, cfg.noise, rng)

        case = {"size": sz, "initial": None, "relax": []}

        case["initial"] = compute_multi_contour(psi0, sz, radii)

        psi = psi0
        for k in range(cfg.relax_steps):
            psi = relax_smooth(psi, cfg.relax_alpha)
            if k in (0, 1, 2, 4, 9, cfg.relax_steps - 1):
                case["relax"].append({"step": k + 1, **compute_multi_contour(psi, sz, radii)})

        report["cases"].append(case)

    # Summarize: count how often we still see n == cfg.n_wind across all contours
    def contour_stats(block):
        ok = [c for c in block["contours"] if c["ok"]]
        if not ok:
            return {"ok_count": 0, "match_count": 0}
        match = [c for c in ok if int(c["n_exc"]) == int(cfg.n_wind)]
        return {"ok_count": len(ok), "match_count": len(match)}

    summary = {"initial": [], "relax": []}
    for case in report["cases"]:
        summary["initial"].append({"size": case["size"], **contour_stats(case["initial"])})
        for rb in case["relax"]:
            summary["relax"].append({"size": case["size"], "step": rb["step"], **contour_stats(rb)})

    report["summary"] = summary

    # Print quick status
    print("=== Winding Stress (A2 harness) ===")
    print(f"Target n_wind: {cfg.n_wind}  noise={cfg.noise}  relax_steps={cfg.relax_steps} alpha={cfg.relax_alpha}")
    for s in summary["initial"]:
        print(f"size={s['size']} initial: ok={s['ok_count']}/{cfg.n_contours} match={s['match_count']}/{cfg.n_contours}")
    # Show last relax block per size
    for case in report["cases"]:
        last = case["relax"][-1] if case["relax"] else None
        if last:
            st = contour_stats(last)
            print(f"size={case['size']} relax@{last['step']:3d}: ok={st['ok_count']}/{cfg.n_contours} match={st['match_count']}/{cfg.n_contours}")

    os.makedirs("results", exist_ok=True)
    out_path = "results/winding_stress_A2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote: {out_path}")

    # This harness doesn't enforce pass/fail yet.
    # For now we just want to see if n=2 is stable/robust or becomes ill-defined under mild smoothing.
    raise SystemExit(0)


if __name__ == "__main__":
    main()