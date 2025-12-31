# scripts/plot_bakeoff_results.py
#!/usr/bin/env python3
"""
Plot C6 bake-off results.

Reads:
  results/bakeoff/bakeoff_results.json

Writes:
  results/bakeoff/bakeoff_comparison.png
  results/bakeoff/bakeoff_comparison.pdf

Run:
  PYTHONPATH=. python scripts/plot_bakeoff_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def main() -> None:
    inpath = Path("results/bakeoff/bakeoff_results.json")
    if not inpath.exists():
        print(f"Missing {inpath}. Run C6 first:")
        print("  PYTHONPATH=. python scripts/checkpoint_C6_bakeoff.py")
        raise SystemExit(1)

    with open(inpath, "r", encoding="utf-8") as f:
        data = json.load(f)

    dft = data["DFT"]
    A = data["BaselineA"]
    B = data["BaselineB"]

    Omega = np.array([r["Omega_hz"] for r in dft], dtype=float)
    t50_dft = np.array([r["t50_s"] for r in dft], dtype=float)
    t50_A = np.array([r["t50_s"] for r in A], dtype=float)
    t50_B = np.array([r["t50_s"] for r in B], dtype=float)

    Omega_ref = float(Omega[0])
    t50_ref = float(t50_dft[0])
    expected = t50_ref * (Omega_ref / Omega)

    # Figure
    fig = plt.figure(figsize=(10, 4.2))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    # Panel 1: recovery scaling
    ax1.plot(Omega, expected, "--", alpha=0.7, label="Expected (∝ 1/Ω)")
    ax1.plot(Omega, t50_dft, "o-", linewidth=2, label="DFT-grounded (ψ-winding)")
    ax1.plot(Omega, t50_A, "s-", linewidth=2, label="Baseline A (refractory)")
    ax1.plot(Omega, t50_B, "^-", linewidth=2, label="Baseline B (shelving)")

    ax1.set_xlabel("Drive Ω (Hz)")
    ax1.set_ylabel("Recovery t50 (s)")
    ax1.set_title("Predictive test: recovery scaling")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 2: relative error
    dft_rel = np.abs(t50_dft - expected) / np.maximum(1e-9, expected)
    A_rel = np.abs(t50_A - expected) / np.maximum(1e-9, expected)
    B_rel = np.abs(t50_B - expected) / np.maximum(1e-9, expected)

    ax2.plot(Omega, dft_rel, "o-", linewidth=2, label="DFT rel err")
    ax2.plot(Omega, A_rel, "s-", linewidth=2, label="Baseline A rel err")
    ax2.plot(Omega, B_rel, "^-", linewidth=2, label="Baseline B rel err")
    ax2.axhline(0.35, linestyle="--", alpha=0.5)
    ax2.axhline(0.60, linestyle="--", alpha=0.5)
    ax2.set_xlabel("Drive Ω (Hz)")
    ax2.set_ylabel("Relative error vs 1/Ω")
    ax2.set_title("Prediction error (lower is better)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()

    outdir = Path("results/bakeoff")
    outdir.mkdir(parents=True, exist_ok=True)
    png = outdir / "bakeoff_comparison.png"
    pdf = outdir / "bakeoff_comparison.pdf"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote: {png}")
    print(f"Wrote: {pdf}")


if __name__ == "__main__":
    main()