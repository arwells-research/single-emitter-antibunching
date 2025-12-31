#!/usr/bin/env python3
# scripts/core_split_stress.py
"""
scripts/core_split_stress.py

Core-splitting stress test for Option B's "single-emitter ceiling" narrative.

We do NOT assume n<=1. We test whether imposing a "single-core" localization
constraint creates pressure for higher windings (n=2) to split into multiple cores.

Method:
- Generate synthetic vortex field with n_wind ∈ {1,2}
- Apply artificial core compression envelope with increasing beta
- At each beta:
  - compute winding n_exc on multiple contours (sanity)
  - analyze "core components" via a proxy (default: phase_grad)
  - report number of connected components and component metrics

Interpretation:
- If for n=2 the core analysis shows multiple distinct components emerging
  under increasing compression (while n_exc remains 2), that supports a
  "multi-core / multi-emitter" reinterpretation.
- If n=2 remains single-component under strong compression, then "ceiling"
  must come from actual DFT energetics/dynamics, not geometry of localization.

Usage:
  PYTHONPATH=. python scripts/core_split_stress.py
  PYTHONPATH=. python scripts/core_split_stress.py --n 2
  PYTHONPATH=. python scripts/core_split_stress.py --n 2 --betas 0,0.5,1,2,3,4
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import numpy as np

from src.topology import compute_n_exc, TopologyError
from src.core import analyze_core, compress_core_envelope


Index2D = Tuple[int, int]


@dataclass
class Cfg:
    n_wind: int
    size: int
    noise: float
    seed: int
    proxy_mode: str
    threshold_frac: float
    min_area: int
    betas: List[float]
    n_contours: int
    r0: float
    r1: float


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


def compute_multi_contour_n(psi: np.ndarray, size: int, radii: List[float]) -> Dict[str, Any]:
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
    ap.add_argument("--n", dest="n_wind", type=int, default=2, help="Winding to test (1 or 2).")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--noise", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--proxy", type=str, default="phase_grad", choices=["phase_grad", "amp_grad", "combo"])
    ap.add_argument("--thr-frac", type=float, default=0.35)
    ap.add_argument("--min-area", type=int, default=12)
    ap.add_argument("--betas", type=str, default="0,0.5,1,2,3,4,6,8")
    ap.add_argument("--n-contours", type=int, default=5)
    ap.add_argument("--r0", type=float, default=0.25)
    ap.add_argument("--r1", type=float, default=0.55)
    args = ap.parse_args()

    betas = [float(x.strip()) for x in args.betas.split(",") if x.strip()]

    cfg = Cfg(
        n_wind=args.n_wind,
        size=args.size,
        noise=args.noise,
        seed=args.seed,
        proxy_mode=args.proxy,
        threshold_frac=args.thr_frac,
        min_area=args.min_area,
        betas=betas,
        n_contours=args.n_contours,
        r0=args.r0,
        r1=args.r1,
    )

    radii = list(np.linspace(cfg.r0, cfg.r1, cfg.n_contours, dtype=float))

    rng = np.random.default_rng(cfg.seed)
    X, Y = make_grid(cfg.size)
    psi0 = synth_vortex_field(X, Y, n_wind=cfg.n_wind)
    psi0 = add_complex_noise(psi0, cfg.noise, rng)

    report: Dict[str, Any] = {"config": cfg.__dict__, "runs": []}

    print("=== Core split stress ===")
    print(f"n_wind={cfg.n_wind} size={cfg.size} noise={cfg.noise} proxy={cfg.proxy_mode}")
    print(f"betas={cfg.betas}")

    for beta in cfg.betas:
        psi = compress_core_envelope(psi0, beta=beta, power=2.0)

        nblock = compute_multi_contour_n(psi, cfg.size, radii)
        # summarize n across contours
        ok_ns = [c["n_exc"] for c in nblock["contours"] if c["ok"]]
        n_mode = None
        if ok_ns:
            # mode of ints
            vals, counts = np.unique(np.array(ok_ns, dtype=int), return_counts=True)
            n_mode = int(vals[int(np.argmax(counts))])

        core = analyze_core(
            psi,
            proxy_mode=cfg.proxy_mode,
            threshold=None,
            threshold_frac_of_max=cfg.threshold_frac,
            min_area=cfg.min_area,
        )

        # record compact component stats
        comps = []
        for c in core.components[:5]:
            comps.append(
                {
                    "area": c.area,
                    "centroid_xy": [c.centroid_xy[0], c.centroid_xy[1]],
                    "bbox": list(c.bbox),
                    "r_eff": c.r_eff,
                }
            )

        row = {
            "beta": beta,
            "n_mode": n_mode,
            "contours": nblock["contours"],
            "core": {
                "proxy": core.proxy_name,
                "thr": core.threshold,
                "n_components": core.n_components,
                "proxy_max": core.proxy_max,
                "proxy_mean": core.proxy_mean,
                "components": comps,
            },
        }
        report["runs"].append(row)

        print(
            f"beta={beta:4.1f}  n_mode={n_mode}  components={core.n_components}  "
            f"largest_area={(core.components[0].area if core.components else 0)}"
        )

    os.makedirs("results", exist_ok=True)
    out_path = f"results/core_split_stress_n{cfg.n_wind}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote: {out_path}")

    raise SystemExit(0)


if __name__ == "__main__":
    main()