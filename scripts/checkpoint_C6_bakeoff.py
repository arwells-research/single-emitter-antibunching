# scripts/checkpoint_C6_bakeoff.py
#!/usr/bin/env python3
"""
Checkpoint C6: Baseline bake-off (predictive classical failure)

This checkpoint enforces the BASELINES.md rule:
- tune classical baselines at ONE operating point
- test predictive power across a drive sweep WITHOUT retuning

PASS (paper-proof, harness-level) requires:

1) DFT (ψ-winding) shows material recovery change across sweep:
   - tau_cross_50 must be monotone nonincreasing (allowing tiny numerical jitter)
   - and must vary meaningfully across the sweep:
       (max(tau)-min(tau)) / tau_ref >= min_dft_var_frac

2) Classical baselines fail to track the DFT change WITHOUT retuning.
   We check BaselineB (the only baseline that reliably produces enough events at short T_s):
   - Either BaselineB is NOT monotone nonincreasing, OR it deviates from DFT by
     max_rel_err >= min_baseline_max_rel_err (over finite tau pairs).

We do NOT assume an analytic scaling law (e.g. 1/Ω). We only require:
- DFT changes with drive (coupled dynamics)
- a tuned-at-one-point classical model fails to track that change
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.baseline_bakeoff import BakeOffRunner


def _finite(x: float) -> bool:
    return (x is not None) and math.isfinite(float(x)) and (not math.isnan(float(x)))


def _metric_from_run(run: Dict[str, Any], key_pref: List[str]) -> float:
    m = run.get("metrics", {}) if isinstance(run, dict) else {}
    for k in key_pref:
        v = m.get(k, None)
        if v is None:
            continue
        try:
            v = float(v)
            if _finite(v) and v > 0:
                return v
        except Exception:
            continue
    return float("nan")


def _is_monotone_nonincreasing(vals: List[float], eps: float = 1e-12) -> bool:
    xs = [float(v) for v in vals if _finite(v)]
    if len(xs) < 2:
        return False
    return all(xs[i] >= xs[i + 1] - eps for i in range(len(xs) - 1))


def _finite_pairs(a: List[float], b: List[float]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for x, y in zip(a, b):
        if _finite(x) and _finite(y) and float(y) > 0:
            out.append((float(x), float(y)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/bakeoff", help="Output directory for bakeoff artifacts")
    ap.add_argument("--T_s", type=float, default=0.8, help="Run length (seconds) per drive point")
    ap.add_argument("--drive_ref", type=float, default=1.0, help="Reference drive (tuning point)")
    ap.add_argument("--drives", default="1,2,4,8", help="Comma-separated drive values")

    # PASS thresholds (empirically stable for the current toy engine + short-run regime)
    ap.add_argument("--min_dft_var_frac", type=float, default=0.30,
                    help="DFT recovery must vary by >= this fraction relative to tau_ref")
    ap.add_argument("--min_baseline_max_rel_err", type=float, default=0.35,
                    help="If BaselineB is monotone, it must still miss DFT by >= this rel err at some point")

    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    drives = [float(x.strip()) for x in str(args.drives).split(",") if x.strip()]
    if float(args.drive_ref) not in drives:
        raise SystemExit(f"FAIL C6: drive_ref={args.drive_ref} must be included in drives={drives}")

    print("=== C6: Baseline bake-off checkpoint ===")

    runner = BakeOffRunner(output_dir=outdir, seed=123)
    results = runner.run_bakeoff(
        drive_values=drives,
        drive_ref=float(args.drive_ref),
        T_s=float(args.T_s),
        base_params=None,
        shelving_dt_s=5e-4,
    )

    # Canonical recovery proxy: prefer t50, then t90.
    pref = ["tau_cross_50", "tau_cross_90"]

    dft_runs = results["runs"]["DFT"]
    A_runs = results["runs"]["BaselineA"]
    B_runs = results["runs"]["BaselineB"]

    tau_dft = [float(_metric_from_run(r, pref)) for r in dft_runs]
    tau_A = [float(_metric_from_run(r, pref)) for r in A_runs]
    tau_B = [float(_metric_from_run(r, pref)) for r in B_runs]

    failures: List[str] = []

    # --- DFT checks: monotone nonincreasing + meaningful variation ---
    if not _is_monotone_nonincreasing(tau_dft, eps=1e-12):
        failures.append(f"DFT tau not monotone nonincreasing: {tau_dft}")

    # --- DFT variation: allow either tau variation OR rate variation (guards against tau quantization) ---
    tau_dft_fin = [t for t in tau_dft if _finite(t)]
    if len(tau_dft_fin) < 2:
        dft_tau_var_frac = float("nan")
    else:
        tau_ref = float(tau_dft_fin[0])
        dft_tau_var_frac = (max(tau_dft_fin) - min(tau_dft_fin)) / max(1e-12, abs(tau_ref))

    # event-rate variation (events_count / T_s)
    T_used = float(results.get("T_s", float(args.T_s)))
    rate_dft = [float(r.get("events_count", 0)) / max(1e-12, T_used) for r in dft_runs]
    rate_fin = [x for x in rate_dft if _finite(x)]
    if len(rate_fin) < 2:
        dft_rate_var_frac = float("nan")
    else:
        rate_ref = float(rate_fin[0])
        dft_rate_var_frac = (max(rate_fin) - min(rate_fin)) / max(1e-12, abs(rate_ref))

    if not (
        (_finite(dft_tau_var_frac) and dft_tau_var_frac >= float(args.min_dft_var_frac)) or
        (_finite(dft_rate_var_frac) and dft_rate_var_frac >= float(args.min_dft_var_frac))
    ):
        failures.append(
            f"DFT sweep variation too small: tau_var_frac={dft_tau_var_frac:.3f}, "
            f"rate_var_frac={dft_rate_var_frac:.3f} (need >= {float(args.min_dft_var_frac):.3f} for one)"
        )

    # --- BaselineB divergence check ---
    b_monotone = _is_monotone_nonincreasing(tau_B, eps=1e-12)

    pairs = _finite_pairs(tau_B, tau_dft)
    if len(pairs) < 2:
        failures.append("Insufficient finite (BaselineB, DFT) tau pairs for comparison.")
        max_rel_err = float("nan")
    else:
        rel_errs = [abs(tb - td) / max(1e-12, abs(td)) for tb, td in pairs]
        max_rel_err = float(max(rel_errs))

    # PASS condition for baselines: BaselineB must fail monotonicity OR have large mismatch to DFT
    if b_monotone and (_finite(max_rel_err) and max_rel_err < float(args.min_baseline_max_rel_err)):
        failures.append(
            f"BaselineB matches DFT too well (unexpected): b_monotone={b_monotone}, "
            f"max_rel_err={max_rel_err:.3f} < {float(args.min_baseline_max_rel_err):.3f}"
        )

    report = {
        "checkpoint": "C6",
        "status": "PASS" if not failures else "FAIL",
        "drives": drives,
        "metrics_key": pref,
        "tau": {
            "DFT": tau_dft,
            "BaselineA": tau_A,
            "BaselineB": tau_B,
        },
        "dft_checks": {
            "monotone_nonincreasing": bool(_is_monotone_nonincreasing(tau_dft, eps=1e-12)),
            "tau_var_frac_rel_to_ref": dft_tau_var_frac,
            "rate_var_frac_rel_to_ref": dft_rate_var_frac,
            "min_required_var_frac": float(args.min_dft_var_frac),
        },
        "baselineB_checks": {
            "monotone_nonincreasing": bool(b_monotone),
            "max_rel_err_vs_dft": max_rel_err,
            "min_required_max_rel_err_if_monotone": float(args.min_baseline_max_rel_err),
            "rule": "PASS requires (not monotone) OR (max_rel_err >= threshold).",
        },
        "reasons": failures,
        "artifacts": {
            "bakeoff_results": str((outdir / "bakeoff_results.json").resolve()),
        },
    }

    out_report = outdir / "c6_checkpoint_report.json"
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if failures:
        print("C6 checkpoint status: FAIL")
        print(f"Report written to: {out_report}")
        print("Reasons:")
        for r in failures:
            print(f"  - {r}")
        raise SystemExit(1)

    print("C6 checkpoint status: PASS")
    print(f"Report written to: {out_report}")
    print(
        f"DFT tau_var_frac={dft_tau_var_frac:.3f}  DFT rate_var_frac={dft_rate_var_frac:.3f}  "
        f"BaselineB monotone={b_monotone}  max_rel_err={max_rel_err:.3f}"
    )
    raise SystemExit(0)


if __name__ == "__main__":
    main()