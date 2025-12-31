#!/usr/bin/env python3
"""
scripts/winding_stability_test.py

Test Group A (Topology Integrity):
- A1: Robust winding computation (contour + perturbation + resolution)
- (Optional stub hook for A2: attempt n>=2 stress test)

This script is intentionally self-contained so it can run before the full
DFT dynamics are implemented. It generates synthetic complex fields with
known winding (vortices) and validates compute_n_exc().

Usage:
  PYTHONPATH=. python scripts/winding_stability_test.py
  PYTHONPATH=. python scripts/winding_stability_test.py --n 0
  PYTHONPATH=. python scripts/winding_stability_test.py --n 1 --noise 1e-3
  PYTHONPATH=. python scripts/winding_stability_test.py --n 1 --sizes 64,96,128
"""

import argparse
import json
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.topology import compute_n_exc, TopologyError


Index2D = Tuple[int, int]


@dataclass
class RunConfig:
    n_wind: int
    sizes: List[int]
    noise: float
    n_contours: int
    contour_radii: List[float]
    seed: int


def make_grid(size: int):
    """
    Create a 2D grid in [-1, 1]x[-1, 1].
    """
    xs = np.linspace(-1.0, 1.0, size, dtype=float)
    ys = np.linspace(-1.0, 1.0, size, dtype=float)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return X, Y


def synth_vortex_field(X, Y, n_wind: int, core_eps: float = 1e-3):
    """
    Synthetic complex field with a known winding number around the origin.

    psi = (r + core_eps) * exp(i * n_wind * phi)

    - For n_wind = 0: no winding.
    - For n_wind = 1: single vortex.
    """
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
    """
    Build an axis-aligned square contour around the center using a radius
    expressed as a fraction of half-width.

    radius_frac in (0,1). Example: 0.35 means radius ~ 0.35*(size/2).
    """
    if not (0.05 <= radius_frac <= 0.95):
        raise ValueError("radius_frac out of safe range")

    c = size // 2
    r = int(round(radius_frac * (size // 2)))
    if r < 2:
        r = 2
    if c - r < 1 or c + r >= size - 1:
        raise ValueError("Contour would touch boundary; adjust radius_frac or size.")

    # top edge: (c-r, c-r) -> (c+r, c-r)
    pts: List[Index2D] = []
    for i in range(c - r, c + r + 1):
        pts.append((i, c - r))
    # right edge: (c+r, c-r+1) -> (c+r, c+r)
    for j in range(c - r + 1, c + r + 1):
        pts.append((c + r, j))
    # bottom edge: (c+r-1, c+r) -> (c-r, c+r)
    for i in range(c + r - 1, c - r - 1, -1):
        pts.append((i, c + r))
    # left edge: (c-r, c+r-1) -> (c-r, c-r+1)
    for j in range(c + r - 1, c - r, -1):
        pts.append((c - r, j))

    # closed contour: ensure last connects to first (compute_n_exc uses phases[-1]-phases[0])
    # We'll explicitly append the first point at end to ensure closure.
    pts.append(pts[0])

    return pts


def run_one(size: int, n_wind: int, noise: float, contour_radii: List[float], rng: np.random.Generator):
    X, Y = make_grid(size)
    psi = synth_vortex_field(X, Y, n_wind=n_wind)
    psi = add_complex_noise(psi, sigma=noise, rng=rng)

    results = []
    for rf in contour_radii:
        contour = make_square_contour_indices(size=size, radius_frac=rf)
        try:
            n = compute_n_exc(psi=psi, contour_indices=contour)
            ok = True
            err = ""
        except TopologyError as e:
            n = None
            ok = False
            err = str(e)
        results.append(
            {
                "size": size,
                "radius_frac": rf,
                "ok": ok,
                "n_exc": n,
                "error": err,
            }
        )

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", dest="n_wind", type=int, default=1, help="Target winding number (0 or 1 recommended).")
    ap.add_argument("--sizes", type=str, default="64,96,128", help="Comma-separated grid sizes.")
    ap.add_argument("--noise", type=float, default=1e-3, help="Complex noise sigma.")
    ap.add_argument("--n-contours", type=int, default=4, help="Number of contours (radii) to test.")
    ap.add_argument("--seed", type=int, default=1234, help="RNG seed.")
    args = ap.parse_args()

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    if not sizes:
        raise SystemExit("No sizes specified.")

    # Choose radii fractions spread out but away from boundaries and core.
    # More radii => stronger contour invariance check.
    if args.n_contours < 2:
        raise SystemExit("--n-contours must be >= 2")
    # Spread in [0.25, 0.55] by default: avoids core singularity and boundaries.
    r0, r1 = 0.25, 0.55
    contour_radii = list(np.linspace(r0, r1, args.n_contours, dtype=float))

    cfg = RunConfig(
        n_wind=args.n_wind,
        sizes=sizes,
        noise=args.noise,
        n_contours=args.n_contours,
        contour_radii=contour_radii,
        seed=args.seed,
    )

    rng = np.random.default_rng(cfg.seed)

    all_results = []
    for sz in cfg.sizes:
        res = run_one(
            size=sz,
            n_wind=cfg.n_wind,
            noise=cfg.noise,
            contour_radii=cfg.contour_radii,
            rng=rng,
        )
        all_results.extend(res)

    # Evaluate pass/fail against A1:
    # - all contours across all sizes must succeed
    # - all returned n_exc must equal the requested winding
    ok_all = True
    failures = []
    for r in all_results:
        if not r["ok"]:
            ok_all = False
            failures.append(r)
            continue
        if int(r["n_exc"]) != int(cfg.n_wind):
            ok_all = False
            failures.append({**r, "error": f"Wrong n_exc (expected {cfg.n_wind})"})

    summary = {
        "config": {
            "n_wind": cfg.n_wind,
            "sizes": cfg.sizes,
            "noise": cfg.noise,
            "n_contours": cfg.n_contours,
            "contour_radii": cfg.contour_radii,
            "seed": cfg.seed,
        },
        "pass_A1": ok_all,
        "n_total": len(all_results),
        "n_fail": len(failures),
        "failures": failures[:20],  # cap for readability
        "results": all_results,
    }

    print("=== Winding Stability Test (A1) ===")
    print(f"Target n_wind: {cfg.n_wind}")
    print(f"Sizes: {cfg.sizes} | Noise sigma: {cfg.noise} | Contours: {cfg.n_contours}")
    print(f"PASS A1: {summary['pass_A1']}  (fails: {summary['n_fail']} of {summary['n_total']})")
    if failures:
        print("\nFirst failures:")
        for f in failures[:10]:
            print(f"  size={f['size']} rf={f['radius_frac']:.3f} ok={f['ok']} n={f.get('n_exc')} err={f.get('error')}")

    # Write machine-readable output
    out_path = "results/winding_stability_A1.json"
    try:
        import os
        os.makedirs("results", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nWrote: {out_path}")
    except Exception as e:
        print(f"\nWARNING: could not write results file: {e}")

    # Exit non-zero on failure (useful for CI)
    raise SystemExit(0 if ok_all else 2)


if __name__ == "__main__":
    main()