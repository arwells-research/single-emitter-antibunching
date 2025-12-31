#!/usr/bin/env python3
# scripts/winding_single_snapshot_probe.py
"""
winding_single_snapshot_probe.py

Single-snapshot diagnostic to answer ONE question:

  Given an analytic vortex ψ(x,y) with known integer winding n_wind,
  does our winding estimator return ~n_wind on plausible contours?

This script intentionally avoids:
- time evolution
- build/unwind mixing
- event extraction
- g2 or spectra

If this fails, the winding detector / contour sampling is broken.
If this passes, the time-engine (build/unwind) is the likely issue.

Run:
  PYTHONPATH=. python scripts/winding_single_snapshot_probe.py

Try explicit cases:
  PYTHONPATH=. python scripts/winding_single_snapshot_probe.py --n 1 --size 97 --noise 0
  PYTHONPATH=. python scripts/winding_single_snapshot_probe.py --n 1 --size 96 --noise 0
  PYTHONPATH=. python scripts/winding_single_snapshot_probe.py --n 1 --size 96 --center-pixel

Exit:
  0 on PASS (at least one contour returns |w-n| <= tol)
  1 on FAIL
"""

from __future__ import annotations

import argparse
import os
import json
from dataclasses import asdict

import numpy as np

from src.psi_proxy import (
    Grid2D,
    make_grid,
    make_vortex_field,
    compute_winding_on_contour,
    square_contour,
)


def _circle_contour_indices(grid: Grid2D, radius: float, npts: int = 512) -> np.ndarray:
    """
    Build a circular contour (row,col indices) around (cx,cy) by sampling points
    on a circle in coordinate space and snapping to nearest grid indices.

    This avoids square-only artifacts and is often more robust.
    """
    r = float(radius)
    if r <= 0 or r >= 0.95:
        raise ValueError("radius must be in (0,0.95)")
    npts = int(npts)
    npts = max(64, npts)

    # grid coordinate vectors (assumes uniform from make_grid)
    # x[0,:] is x coordinate along columns; y[:,0] is y along rows
    x_vec = grid.x[0, :].astype(float)
    y_vec = grid.y[:, 0].astype(float)

    ang = np.linspace(0.0, 2.0 * np.pi, npts, endpoint=False)
    xs = grid.cx + r * np.cos(ang)
    ys = grid.cy + r * np.sin(ang)

    # nearest index mapping
    # (argmin over absolute difference; O(N*npts) but small sizes)
    cols = np.array([int(np.argmin(np.abs(x_vec - xx))) for xx in xs], dtype=int)
    rows = np.array([int(np.argmin(np.abs(y_vec - yy))) for yy in ys], dtype=int)

    contour = np.stack([rows, cols], axis=1)

    # remove consecutive duplicates (snapping can repeat indices)
    keep = [0]
    for i in range(1, len(contour)):
        if contour[i, 0] != contour[i - 1, 0] or contour[i, 1] != contour[i - 1, 1]:
            keep.append(i)
    contour = contour[keep]

    # ensure closed
    if contour.shape[0] < 4:
        raise RuntimeError("circle contour collapsed; increase radius or npts")
    if not (contour[0, 0] == contour[-1, 0] and contour[0, 1] == contour[-1, 1]):
        contour = np.vstack([contour, contour[0:1]])

    return contour.astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1, help="Target vortex winding number")
    ap.add_argument("--size", type=int, default=96, help="Grid size (NxN)")
    ap.add_argument("--core-sigma", type=float, default=0.08)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.05, help="PASS tolerance |w-n| <= tol")

    ap.add_argument(
        "--center-pixel",
        action="store_true",
        help=(
            "Force center to the coordinate of the central pixel (N//2,N//2). "
            "Useful for even N when 0.0 is not a grid point."
        ),
    )

    ap.add_argument(
        "--radii",
        type=str,
        default="0.20,0.30,0.35,0.45,0.55",
        help="Comma-separated contour radii in coordinate units (0..~1)",
    )

    ap.add_argument(
        "--out",
        type=str,
        default="results/winding_single_snapshot_probe.json",
        help="Write JSON results here (optional)",
    )

    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # Build grid
    if args.center_pixel:
        # Create grid first to read its coordinate arrays, then set center to central pixel
        tmp = make_grid(args.size)
        c = args.size // 2
        center = (float(tmp.x[c, c]), float(tmp.y[c, c]))
        grid = make_grid(args.size, center=center)
    else:
        grid = make_grid(args.size)

    # Make analytic vortex
    psi = make_vortex_field(
        grid,
        n_wind=int(args.n),
        core_sigma=float(args.core_sigma),
        noise_sigma=float(args.noise),
        rng=rng,
        phase_offset=0.0,
    )

    radii = [float(x.strip()) for x in str(args.radii).split(",") if x.strip()]
    if not radii:
        raise ValueError("no radii provided")

    results = {
        "params": {
            "n": int(args.n),
            "size": int(args.size),
            "core_sigma": float(args.core_sigma),
            "noise": float(args.noise),
            "seed": int(args.seed),
            "tol": float(args.tol),
            "center_pixel": bool(args.center_pixel),
            "grid_center": [float(grid.cx), float(grid.cy)],
            "radii": radii,
        },
        "square": [],
        "circle": [],
        "pass": False,
    }

    print("=== Winding single snapshot probe ===")
    print(f"target n={args.n}  size={args.size}  core_sigma={args.core_sigma}  noise={args.noise}")
    print(f"grid center (cx,cy)=({grid.cx:.6f},{grid.cy:.6f})  center_pixel={args.center_pixel}")
    print(f"radii={radii}")
    print("")

    ok_any = False

    for r in radii:
        # Square contour
        sq = square_contour(grid, radius=r)
        w_sq = compute_winding_on_contour(psi, sq)
        err_sq = abs(w_sq - float(args.n))
        ok_sq = err_sq <= float(args.tol)
        ok_any = ok_any or ok_sq
        results["square"].append({"radius": r, "winding": float(w_sq), "err": float(err_sq), "ok": bool(ok_sq)})

        # Circle contour
        try:
            cc = _circle_contour_indices(grid, radius=r, npts=512)
            w_cc = compute_winding_on_contour(psi, cc)
            err_cc = abs(w_cc - float(args.n))
            ok_cc = err_cc <= float(args.tol)
            ok_any = ok_any or ok_cc
            results["circle"].append({"radius": r, "winding": float(w_cc), "err": float(err_cc), "ok": bool(ok_cc)})
        except Exception as e:
            results["circle"].append({"radius": r, "error": str(e)})

        # Print row
        sq_str = f"square w={w_sq:+.6f} err={err_sq:.6f} {'OK' if ok_sq else 'no'}"
        if "winding" in results["circle"][-1]:
            w_cc = results["circle"][-1]["winding"]
            err_cc = results["circle"][-1]["err"]
            ok_cc = results["circle"][-1]["ok"]
            cc_str = f"circle w={w_cc:+.6f} err={err_cc:.6f} {'OK' if ok_cc else 'no'}"
        else:
            cc_str = f"circle ERROR: {results['circle'][-1]['error']}"
        print(f"r={r:.3f} | {sq_str} | {cc_str}")

    results["pass"] = bool(ok_any)

    # Write JSON
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote: {args.out}")

    if ok_any:
        print("\nPASS: at least one contour returned winding near target.")
        raise SystemExit(0)
    else:
        print("\nFAIL: no contour returned winding near target.")
        print("Next steps:")
        print("- Try --center-pixel for even sizes (96,128,...)")
        print("- Try --size 97 (odd) as a control")
        print("- If still failing, winding detector or contour sampling is broken.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()