#!/usr/bin/env python3
# scripts/psi_winding_event_demo.py
"""
psi_winding_event_demo.py

End-to-end demo:
- generate ψ(t) via psi-winding engine (vortex center motion)
- compute n(t) from ψ(t)
- extract events via:
    Mapping W*: raw-winding threshold crossing (robust)
    Mapping E:  P_rad peak during n=1 segments
- compute g2 metrics from extracted events (sanity-level)

Outputs:
- results/psi_winding_event_demo.json

Run:
  PYTHONPATH=. python scripts/psi_winding_event_demo.py --noise 0
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import numpy as np

from src.g2 import estimate_g2
from scripts.g2_metrics import compute_g2_metrics, metrics_dict
from src.toy_engine_psiwinding import PsiWindingParams, run_psiwinding
from src.event_mapping import (
    EventSeries,
    events_from_prad_peaks_during_unwind,
)


def events_from_winding_crossing(
    t: np.ndarray,
    w_raw: np.ndarray,
    *,
    thresh: float = 0.5,
    direction: str = "down",
) -> EventSeries:
    """
    Robust event detection from raw winding w_raw(t).

    direction:
      - "down": detect crossings from >=thresh to <thresh (interpreted as 1->0)
      - "up":   detect crossings from <thresh to >=thresh (0->1)
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w_raw, dtype=float)
    if len(t) != len(w):
        raise ValueError("t and w_raw length mismatch")
    if len(t) < 2:
        return EventSeries(events=np.array([], dtype=float), events_by_segment=[])

    thr = float(thresh)
    d = str(direction).strip().lower()
    if d not in ("down", "up"):
        raise ValueError("direction must be 'down' or 'up'")

    ev = []
    segs = []
    for k in range(1, len(t)):
        if d == "down":
            if w[k - 1] >= thr and w[k] < thr:
                ev.append(float(t[k]))
                segs.append(np.array([float(t[k])], dtype=float))
        else:
            if w[k - 1] < thr and w[k] >= thr:
                ev.append(float(t[k]))
                segs.append(np.array([float(t[k])], dtype=float))

    return EventSeries(events=np.array(ev, dtype=float), events_by_segment=segs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--dt", type=float, default=1e-5)
    ap.add_argument("--t-max", type=float, default=0.20)
    ap.add_argument("--noise", type=float, default=0.001)
    ap.add_argument("--relax-steps", type=int, default=3)
    ap.add_argument("--relax-alpha", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)

    # NEW: engine motion knobs
    ap.add_argument("--center-speed", type=float, default=20.0, help="vortex center speed (units/s)")
    ap.add_argument("--center-margin", type=float, default=0.06, help="outside margin beyond contour radius")

    # g2 params
    ap.add_argument("--tau-max", type=float, default=0.01)
    ap.add_argument("--nbins", type=int, default=200)

    # winding-crossing mapping params
    ap.add_argument("--w-thresh", type=float, default=0.5)

    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    p = PsiWindingParams(
        size=args.size,
        dt_s=args.dt,
        t_max_s=args.t_max,
        noise_sigma=args.noise,
        relax_steps=args.relax_steps,
        relax_alpha=args.relax_alpha,
    )

    # attach motion knobs even if PsiWindingParams didn't originally define them
    setattr(p, "center_speed", float(args.center_speed))
    setattr(p, "center_margin", float(args.center_margin))

    run = run_psiwinding(p, seed=args.seed)

    # Events
    evW = events_from_winding_crossing(run.t, run.n_raw, thresh=args.w_thresh, direction="down")

    evE = events_from_prad_peaks_during_unwind(
        run.t,
        run.psi_series,
        run.n_series,
        dt=p.dt_s,
        unwind_n=1,
        min_segment_len=3,
        peak_mode="max",
    )

    def g2_bundle(events: np.ndarray):
        if len(events) < 50:
            return {"n_events": int(len(events)), "ok": False}
        g2 = estimate_g2(events, tau_max=args.tau_max, nbins=args.nbins)
        m = compute_g2_metrics(g2.tau_centers, g2.g2, k=5)
        return {
            "n_events": int(len(events)),
            "ok": True,
            "tau_centers": g2.tau_centers.tolist(),
            "g2": g2.g2.tolist(),
            "counts": g2.counts.tolist(),
            "metrics": metrics_dict(m),
        }

    out = {
        "params": asdict(p) if hasattr(p, "__dataclass_fields__") else {},
        "motion": {"center_speed": float(args.center_speed), "center_margin": float(args.center_margin)},
        "summary": {
            "T": int(len(run.t)),
            "n_unique": sorted(list(set(map(int, run.n_series.tolist())))),
            "n_events_W": int(len(evW.events)),
            "n_events_E": int(len(evE.events)),
            "winding_raw_minmax": [float(np.min(run.n_raw)), float(np.max(run.n_raw))],
        },
        "events": {"W": evW.events.tolist(), "E": evE.events.tolist()},
        "g2": {"W": g2_bundle(evW.events), "E": g2_bundle(evE.events)},
    }

    print("=== psi winding event demo ===")
    print(f"n_unique={out['summary']['n_unique']}")
    print(f"events_W={out['summary']['n_events_W']}  events_E={out['summary']['n_events_E']}")

    if out["g2"]["W"].get("ok"):
        m = out["g2"]["W"]["metrics"]
        print(f"Mapping W*: g2_first={m['g2_first_bin']:.3f} t50={m['tau_cross_50']:.6f} t90={m['tau_cross_90']:.6f}")
    else:
        print("Mapping W*: too few events for g2")

    if out["g2"]["E"].get("ok"):
        m = out["g2"]["E"]["metrics"]
        print(f"Mapping E:  g2_first={m['g2_first_bin']:.3f} t50={m['tau_cross_50']:.6f} t90={m['tau_cross_90']:.6f}")
    else:
        print("Mapping E: too few events for g2")

    path = "results/psi_winding_event_demo.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nWrote: {path}")
    raise SystemExit(0)


if __name__ == "__main__":
    main()