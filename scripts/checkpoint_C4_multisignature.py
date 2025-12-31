#!/usr/bin/env python3
# scripts/checkpoint_C4_multisignature.py
"""
Checkpoint C4: Multi-signature harness validation (AM toy)

This script validates that the repo's "multi-signature harness" behavior is intact:
- Correlation signature (g2):
  - baseline shows strong antibunching (g2_first ~ 0, mid ~ 1)
  - fast_recover has *shorter* recovery times than baseline
  - background washes out antibunching (g2_first near 1), mid still ~ 1
- Spectral signature (PSD peaks):
  - carrier near omega0
  - sidebands near omega0 ± Omega_mod
  - peaks do not drift across cases

It reads:
  results/toy_multisignature_demo_am.json

Run:
  PYTHONPATH=. python scripts/toy_multisignature_demo_am.py
  PYTHONPATH=. python scripts/checkpoint_C4_multisignature.py

Exit code:
  0 on PASS, 1 on FAIL

All markdown should be in a code block (per repo convention).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


def _isfinite(x: float) -> bool:
    return (x is not None) and (not math.isnan(x)) and math.isfinite(x)


@dataclass
class CaseData:
    tag: str
    g2_first: float
    g2_mid: float
    t50: float
    t90: float
    carrier: float
    sb_plus: float
    sb_minus: float
    exp_carrier: float
    exp_sb_plus: float
    exp_sb_minus: float
    df_hz: float


def load_cases(path: str) -> Dict[str, CaseData]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = data.get("cases", [])
    out: Dict[str, CaseData] = {}

    for c in cases:
        tag = str(c.get("tag", ""))
        if not tag:
            continue

        g2sum = c["g2"]["summary"]
        g2met = c["g2"]["metrics"]

        psd = c["psd"]
        exp = psd["expected"]
        peaks = psd["peaks"]

        df_hz = float(psd.get("df_hz", float("nan")))

        out[tag] = CaseData(
            tag=tag,
            g2_first=float(g2met["g2_first_bin"]),
            g2_mid=float(g2sum["g2_mid_mean"]),
            t50=float(g2met["tau_cross_50"]),
            t90=float(g2met["tau_cross_90"]),
            carrier=float(peaks["carrier"]["f_hz"]),
            sb_plus=float(peaks["sideband_plus"]["f_hz"]),
            sb_minus=float(peaks["sideband_minus"]["f_hz"]),
            exp_carrier=float(exp["carrier_hz"]),
            exp_sb_plus=float(exp["sideband_plus_hz"]),
            exp_sb_minus=float(exp["sideband_minus_hz"]),
            df_hz=df_hz,
        )

    return out


def close_enough(actual: float, expected: float, tol: float) -> bool:
    return abs(actual - expected) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--infile",
        default="results/toy_multisignature_demo_am.json",
        help="Input JSON produced by toy_multisignature_demo_am.py",
    )

    # G2 thresholds (tuned for stability but still meaningful)
    ap.add_argument("--baseline_g2_first_max", type=float, default=0.05)
    ap.add_argument("--baseline_g2_mid_tol", type=float, default=0.05)   # |mid-1| <= tol
    ap.add_argument("--background_g2_first_min", type=float, default=0.70)
    ap.add_argument("--background_g2_mid_tol", type=float, default=0.08)

    # Recovery improvement requirement: fast_recover must reduce t50/t90 by at least this fraction
    ap.add_argument("--min_recovery_improvement_frac", type=float, default=0.25)  # 25%

    # Spectral tolerances:
    # Default: 1 FFT bin + a small cushion
    ap.add_argument("--psd_bins_tol", type=float, default=1.25)

    args = ap.parse_args()

    if not os.path.exists(args.infile):
        print(f"FAIL C4: missing input file: {args.infile}")
        raise SystemExit(1)

    cases = load_cases(args.infile)
    required = ["baseline", "fast_recover", "background"]
    missing = [t for t in required if t not in cases]
    if missing:
        print(f"FAIL C4: missing required cases in JSON: {missing}")
        raise SystemExit(1)

    base = cases["baseline"]
    fast = cases["fast_recover"]
    bg = cases["background"]

    fails: List[str] = []

    # --- G2 checks ---
    # Baseline
    if not (base.g2_first <= args.baseline_g2_first_max):
        fails.append(f"baseline g2_first={base.g2_first:.3f} > {args.baseline_g2_first_max:.3f}")

    if not (abs(base.g2_mid - 1.0) <= args.baseline_g2_mid_tol):
        fails.append(f"baseline g2_mid={base.g2_mid:.3f} not within ±{args.baseline_g2_mid_tol:.3f} of 1.0")

    if not (_isfinite(base.t50) and _isfinite(base.t90) and base.t90 >= base.t50):
        fails.append(f"baseline t50/t90 invalid: t50={base.t50} t90={base.t90}")

    # Fast recover should improve timescale
    if not (_isfinite(fast.t50) and _isfinite(fast.t90)):
        fails.append(f"fast_recover t50/t90 invalid: t50={fast.t50} t90={fast.t90}")
    else:
        # require fractional decrease compared to baseline
        if _isfinite(base.t50) and base.t50 > 0:
            frac = (base.t50 - fast.t50) / base.t50
            if frac < args.min_recovery_improvement_frac:
                fails.append(
                    f"fast_recover t50 improvement frac={frac:.3f} < {args.min_recovery_improvement_frac:.3f} "
                    f"(base={base.t50:.6f}, fast={fast.t50:.6f})"
                )
        if _isfinite(base.t90) and base.t90 > 0:
            frac = (base.t90 - fast.t90) / base.t90
            if frac < args.min_recovery_improvement_frac:
                fails.append(
                    f"fast_recover t90 improvement frac={frac:.3f} < {args.min_recovery_improvement_frac:.3f} "
                    f"(base={base.t90:.6f}, fast={fast.t90:.6f})"
                )

    # Background washout
    if not (bg.g2_first >= args.background_g2_first_min):
        fails.append(f"background g2_first={bg.g2_first:.3f} < {args.background_g2_first_min:.3f}")

    if not (abs(bg.g2_mid - 1.0) <= args.background_g2_mid_tol):
        fails.append(f"background g2_mid={bg.g2_mid:.3f} not within ±{args.background_g2_mid_tol:.3f} of 1.0")

    # --- PSD peak checks ---
    # Use baseline df_hz as reference if finite; otherwise fall back to a conservative tol=10 Hz.
    df = base.df_hz if _isfinite(base.df_hz) and base.df_hz > 0 else 10.0
    psd_tol = max(10.0, args.psd_bins_tol * df)

    def check_psd(cd: CaseData, label: str):
        if not close_enough(cd.carrier, cd.exp_carrier, psd_tol):
            fails.append(f"{label} carrier={cd.carrier:.2f} not within ±{psd_tol:.2f} of exp {cd.exp_carrier:.2f}")
        if not close_enough(cd.sb_plus, cd.exp_sb_plus, psd_tol):
            fails.append(f"{label} +sb={cd.sb_plus:.2f} not within ±{psd_tol:.2f} of exp {cd.exp_sb_plus:.2f}")
        if not close_enough(cd.sb_minus, cd.exp_sb_minus, psd_tol):
            fails.append(f"{label} -sb={cd.sb_minus:.2f} not within ±{psd_tol:.2f} of exp {cd.exp_sb_minus:.2f}")

    check_psd(base, "baseline")
    check_psd(fast, "fast_recover")
    check_psd(bg, "background")

    # Additional "no drift across cases" check: carrier should match across cases within tol
    for (a, b, name) in [(base, fast, "baseline vs fast_recover"), (base, bg, "baseline vs background")]:
        if not close_enough(a.carrier, b.carrier, psd_tol):
            fails.append(f"carrier drift {name}: {a.carrier:.2f} vs {b.carrier:.2f} (tol ±{psd_tol:.2f})")
        if not close_enough(a.sb_plus, b.sb_plus, psd_tol):
            fails.append(f"+sb drift {name}: {a.sb_plus:.2f} vs {b.sb_plus:.2f} (tol ±{psd_tol:.2f})")
        if not close_enough(a.sb_minus, b.sb_minus, psd_tol):
            fails.append(f"-sb drift {name}: {a.sb_minus:.2f} vs {b.sb_minus:.2f} (tol ±{psd_tol:.2f})")

    if fails:
        print("FAIL C4: Multi-signature harness checkpoint failed:")
        for s in fails:
            print(f"  - {s}")
        raise SystemExit(1)

    print("PASS C4: Multi-signature harness checkpoint OK.")
    print(f"  PSD tolerance: ±{psd_tol:.2f} Hz (df={df:.2f} Hz, bins_tol={args.psd_bins_tol})")
    print(f"  baseline: g2_first={base.g2_first:.3f}  mid={base.g2_mid:.3f}  t50={base.t50:.6f}  t90={base.t90:.6f}")
    print(f"  fast_rec:  g2_first={fast.g2_first:.3f}  mid={fast.g2_mid:.3f}  t50={fast.t50:.6f}  t90={fast.t90:.6f}")
    print(f"  background:g2_first={bg.g2_first:.3f}  mid={bg.g2_mid:.3f}  t50={bg.t50:.6f}  t90={bg.t90:.6f}")
    raise SystemExit(0)


if __name__ == "__main__":
    main()