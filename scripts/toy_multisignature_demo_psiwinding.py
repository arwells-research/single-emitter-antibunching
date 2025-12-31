#!/usr/bin/env python3
# scripts/toy_multisignature_demo_psiwinding.py
"""
toy_multisignature_demo_psiwinding.py

ψ-winding multi-signature harness demo:
- generate ψ(t) via run_psiwinding()
- extract events via:
    W*: raw winding threshold crossing (robust)
    E:  P_rad peak during n=1 segments
- compute g2 metrics
- optionally add a "background" channel to wash out the dip

Scenarios:
- baseline: nominal speed
- fast_recover: faster center_speed => smaller t50/t90
- background: add random spurious events + optional timestamp jitter

Output:
- results/toy_multisignature_demo_psiwinding.json

Run:
  PYTHONPATH=. python scripts/toy_multisignature_demo_psiwinding.py
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from typing import Dict, Any, Tuple

import numpy as np

from src.g2 import estimate_g2
from scripts.g2_metrics import compute_g2_metrics, metrics_dict
from src.toy_engine_psiwinding import PsiWindingParams, run_psiwinding
from src.event_mapping import EventSeries, events_from_prad_peaks_during_unwind


def events_from_winding_crossing(
    t: np.ndarray,
    w_raw: np.ndarray,
    *,
    thresh: float = 0.5,
    direction: str = "down",
) -> EventSeries:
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


def _g2_metrics_from_events(events: np.ndarray, *, tau_max: float, nbins: int) -> Dict[str, Any]:
    events = np.asarray(events, dtype=float)
    if len(events) < 50:
        return {"ok": False, "n_events": int(len(events))}

    g2 = estimate_g2(events, tau_max=tau_max, nbins=nbins)

    tau = np.asarray(g2.tau_centers, dtype=float)
    g = np.asarray(g2.g2, dtype=float)
    n = int(g.shape[0])

    # mid: mean g2 over the middle third of bins (useful, but not a checkpoint invariant)
    if n < 9:
        mid_mean = float(np.mean(g))
    else:
        lo = n // 3
        hi = 2 * n // 3
        mid_mean = float(np.mean(g[lo:hi]))

    # Use your existing scalar-metrics helper for g2_first/t50/t90 when available.
    m = compute_g2_metrics(g2.tau_centers, g2.g2, k=5)
    md = metrics_dict(m)

    def _k(*names: str):
        for nm in names:
            if nm in md:
                return md[nm]
        return None

    g2_first = _k("g2_first", "g2_first_bin", "g2_first_bin_value")
    if g2_first is None:
        g2_first = float(g[0])

    t50 = _k("tau_cross_50", "tau_50", "t50")
    t90 = _k("tau_cross_90", "tau_90", "t90")

    # ---- Adaptive tail definition ----
    # We want "long-delay" behavior, but renewal/periodic processes overshoot near the cycle time.
    # So define tail_start using t90 if available:
    #   tail_start = min(0.8*tau_max, 3*t90)
    # This pushes the tail window beyond the recovery region without depending on arbitrary bin thirds.
    t90_val = float(t90) if t90 is not None else float("nan")
    if np.isfinite(t90_val) and t90_val > 0:
        tail_start = min(float(tau_max) * 0.8, 3.0 * t90_val)
    else:
        # fallback: last third of window
        tail_start = float(tau_max) * (2.0 / 3.0)

    mask = tau >= tail_start
    tail_mean = float(np.mean(g[mask])) if np.any(mask) else float(np.mean(g))

    out = {
        "ok": True,
        "n_events": int(len(events)),
        "g2_first": float(g2_first),
        "mid": float(mid_mean),
        "tail": float(tail_mean),
        "t50": float(t50) if t50 is not None else float("nan"),
        "t90": float(t90) if t90 is not None else float("nan"),
        "tail_start": float(tail_start),
    }

    # Optional extras if present (do not rely on these in checkpoints)
    g2_min5 = _k("g2_min5", "g2_min_k", "g2_min_k5", "g2_min_k_mean")
    if g2_min5 is not None:
        out["g2_min5"] = float(g2_min5)

    return out


def _add_background(
    events: np.ndarray,
    *,
    t_max: float,
    frac_spurious: float,
    jitter_s: float,
    seed: int,
) -> np.ndarray:
    """
    Add spurious events and optional timestamp jitter to wash out antibunching.

    - frac_spurious: spurious count relative to true event count
    - jitter_s: gaussian jitter applied to all event times (clipped to [0,t_max])
    """
    rng = np.random.default_rng(seed)
    ev = np.asarray(events, dtype=float).copy()

    if jitter_s and float(jitter_s) > 0:
        ev = ev + float(jitter_s) * rng.standard_normal(ev.shape)
        ev = np.clip(ev, 0.0, float(t_max))

    n_spur = int(np.round(float(frac_spurious) * len(ev)))
    if n_spur > 0:
        spur = rng.random(n_spur) * float(t_max)
        ev = np.concatenate([ev, spur])

    ev.sort()
    return ev


def _run_case(
    *,
    name: str,
    base_params: PsiWindingParams,
    center_speed: float,
    noise_sigma: float,
    w_thresh: float,
    tau_max: float,
    nbins: int,
    add_bg: bool,
    frac_spurious: float,
    jitter_s: float,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    p = PsiWindingParams(**asdict(base_params))
    p.noise_sigma = float(noise_sigma)
    setattr(p, "center_speed", float(center_speed))

    run = run_psiwinding(p, seed=seed)

    evW = events_from_winding_crossing(run.t, run.n_raw, thresh=w_thresh, direction="down").events
    evE = events_from_prad_peaks_during_unwind(
        run.t,
        run.psi_series,
        run.n_series,
        dt=p.dt_s,
        unwind_n=1,
        min_segment_len=3,
        peak_mode="max",
    ).events

    if add_bg:
        evW = _add_background(evW, t_max=p.t_max_s, frac_spurious=frac_spurious, jitter_s=jitter_s, seed=seed + 11)
        evE = _add_background(evE, t_max=p.t_max_s, frac_spurious=frac_spurious, jitter_s=jitter_s, seed=seed + 23)

    mW = _g2_metrics_from_events(evW, tau_max=tau_max, nbins=nbins)
    mE = _g2_metrics_from_events(evE, tau_max=tau_max, nbins=nbins)

    # one-line print
    def _fmt(m: Dict[str, Any]) -> str:
        if not m.get("ok"):
            return f"N={m.get('n_events',0):5d} (insufficient)"
        return (
            f"N={m['n_events']:5d} g2_first={m['g2_first']:.3f} mid={m['mid']:.3f} "
            f"t50={m['t50']:.6f} t90={m['t90']:.6f}"
        )

    print(f"{name:<12s} W*: {_fmt(mW)} | E: {_fmt(mE)}")

    return mW, mE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--dt", type=float, default=1e-4)
    ap.add_argument("--t-max", type=float, default=1.0)
    ap.add_argument("--relax-steps", type=int, default=1)
    ap.add_argument("--relax-alpha", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--w-thresh", type=float, default=0.5)
    ap.add_argument("--tau-max", type=float, default=0.05)
    ap.add_argument("--nbins", type=int, default=250)

    ap.add_argument("--baseline-speed", type=float, default=150.0)
    ap.add_argument("--fast-speed", type=float, default=300.0)

    # background washout knobs
    ap.add_argument("--bg-frac-spurious", type=float, default=1.0)
    ap.add_argument("--bg-jitter-s", type=float, default=0.001)

    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    base = PsiWindingParams(
        size=args.size,
        dt_s=args.dt,
        t_max_s=args.t_max,
        noise_sigma=0.0,
        relax_steps=args.relax_steps,
        relax_alpha=args.relax_alpha,
    )

    print("=== toy multisignature demo (psi-winding) ===")
    print(f"grid={args.size} dt={args.dt} t_max={args.t_max} w_thresh={args.w_thresh} tau_max={args.tau_max} nbins={args.nbins}")
    print("")

    mW_base, mE_base = _run_case(
        name="baseline",
        base_params=base,
        center_speed=args.baseline_speed,
        noise_sigma=0.0,
        w_thresh=args.w_thresh,
        tau_max=args.tau_max,
        nbins=args.nbins,
        add_bg=False,
        frac_spurious=0.0,
        jitter_s=0.0,
        seed=args.seed + 1,
    )

    mW_fast, mE_fast = _run_case(
        name="fast_recover",
        base_params=base,
        center_speed=args.fast_speed,
        noise_sigma=0.0,
        w_thresh=args.w_thresh,
        tau_max=args.tau_max,
        nbins=args.nbins,
        add_bg=False,
        frac_spurious=0.0,
        jitter_s=0.0,
        seed=args.seed + 2,
    )

    mW_bg, mE_bg = _run_case(
        name="background",
        base_params=base,
        center_speed=args.baseline_speed,
        noise_sigma=0.0,
        w_thresh=args.w_thresh,
        tau_max=args.tau_max,
        nbins=args.nbins,
        add_bg=True,
        frac_spurious=args.bg_frac_spurious,
        jitter_s=args.bg_jitter_s,
        seed=args.seed + 3,
    )

    out = {
        "params": {
            "base": asdict(base),
            "w_thresh": float(args.w_thresh),
            "tau_max": float(args.tau_max),
            "nbins": int(args.nbins),
            "baseline_speed": float(args.baseline_speed),
            "fast_speed": float(args.fast_speed),
            "bg_frac_spurious": float(args.bg_frac_spurious),
            "bg_jitter_s": float(args.bg_jitter_s),
        },
        "baseline": {"W": mW_base, "E": mE_base},
        "fast_recover": {"W": mW_fast, "E": mE_fast},
        "background": {"W": mW_bg, "E": mE_bg},
    }

    path = "results/toy_multisignature_demo_psiwinding.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nWrote: {path}")


if __name__ == "__main__":
    main()