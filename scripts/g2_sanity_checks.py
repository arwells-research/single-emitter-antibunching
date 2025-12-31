#!/usr/bin/env python3
# scripts/g2_sanity_checks.py
"""
Sanity checks for g^(2)(tau) estimator using synthetic event processes.

Processes:
1) Poisson (stationary): g2 ~ 1
2) Refractory renewal (dead time): g2(0) dip
3) Clustered (bunched) process: g2(0) bump

Usage:
  PYTHONPATH=. python scripts/g2_sanity_checks.py
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, Any

import numpy as np

from src.g2 import estimate_g2


@dataclass
class SynthConfig:
    T: float = 5.0              # seconds
    rate: float = 2000.0        # events/sec
    tau_max: float = 0.010      # 10 ms
    nbins: int = 200
    seed: int = 1234

    # refractory
    dead_time: float = 0.0003   # 0.3 ms

    # clustered process
    cluster_rate: float = 80.0      # clusters/sec
    mean_cluster_size: float = 8.0  # events per cluster (mean)
    cluster_jitter: float = 0.0002  # seconds spread within cluster


def poisson_process(T: float, rate: float, rng: np.random.Generator) -> np.ndarray:
    t = []
    cur = 0.0
    while cur < T:
        cur += rng.exponential(1.0 / rate)
        if cur < T:
            t.append(cur)
    return np.array(t, dtype=float)


def refractory_renewal(T: float, rate: float, dead_time: float, rng: np.random.Generator) -> np.ndarray:
    """
    Classical renewal process with hard dead time:
      wait dead_time, then exponential waiting with mean 1/rate.
    """
    t = []
    cur = 0.0
    while cur < T:
        cur += dead_time
        cur += rng.exponential(1.0 / rate)
        if cur < T:
            t.append(cur)
    return np.array(t, dtype=float)


def clustered_process(T: float, cluster_rate: float, mean_cluster_size: float, jitter: float, rng: np.random.Generator) -> np.ndarray:
    """
    Simple clustered/bunched point process:
      - cluster centers are Poisson
      - each cluster produces K events (K ~ Poisson(mean_cluster_size) but >=1)
      - events are distributed around center with Gaussian jitter
    """
    centers = poisson_process(T, cluster_rate, rng)
    ts = []
    for c in centers:
        K = max(1, int(rng.poisson(mean_cluster_size)))
        offsets = rng.normal(0.0, jitter, size=K)
        for off in offsets:
            x = c + off
            if 0.0 < x < T:
                ts.append(x)
    ts = np.array(ts, dtype=float)
    ts.sort()
    ts = np.unique(ts)
    return ts


def summarize_g2(tag: str, tau: np.ndarray, g2: np.ndarray, *, near_tau_max: float) -> Dict[str, Any]:
    """
    Summarize g2 using:
      - near0 window: tau <= near_tau_max
      - mid window:   40%..60% of tau grid
    """
    tau = np.asarray(tau, dtype=float)
    g2 = np.asarray(g2, dtype=float)
    n = len(tau)

    near_mask = tau <= near_tau_max
    if not np.any(near_mask):
        # fallback: at least first bin
        near_mask = np.zeros_like(tau, dtype=bool)
        near_mask[0] = True

    b0 = int(0.40 * n)
    b1 = int(0.60 * n)

    return {
        "tag": tag,
        "near_tau_max": float(near_tau_max),
        "g2_near0_mean": float(np.mean(g2[near_mask])),
        "g2_near0_min": float(np.min(g2[near_mask])),
        "g2_mid_mean": float(np.mean(g2[b0:b1])),
        "g2_mid_std": float(np.std(g2[b0:b1])),
        "g2_min": float(np.min(g2)),
        "g2_max": float(np.max(g2)),
    }


def main():
    cfg = SynthConfig()
    rng = np.random.default_rng(cfg.seed)

    os.makedirs("results", exist_ok=True)

    outputs: Dict[str, Any] = {}

    # 1) Poisson
    t1 = poisson_process(cfg.T, cfg.rate, rng)
    r1 = estimate_g2(t1, tau_max=cfg.tau_max, nbins=cfg.nbins)
    # near window: small fraction of tau_max (Poisson should be flat anyway)
    s1 = summarize_g2("poisson", r1.tau_centers, r1.g2, near_tau_max=0.001 * cfg.tau_max)
    outputs["poisson"] = {
        "N": int(len(t1)),
        "rate_hz": float(r1.rate_hz),
        "T_obs_s": float(r1.T_obs_s),
        "summary": s1,
    }

    # 2) Refractory renewal
    t2 = refractory_renewal(cfg.T, cfg.rate, cfg.dead_time, rng)
    r2 = estimate_g2(t2, tau_max=cfg.tau_max, nbins=cfg.nbins)
    # near window tied to dead time (this is the key fix)
    s2 = summarize_g2("refractory", r2.tau_centers, r2.g2, near_tau_max=1.2 * cfg.dead_time)
    outputs["refractory"] = {
        "N": int(len(t2)),
        "dead_time_s": float(cfg.dead_time),
        "rate_hz": float(r2.rate_hz),
        "summary": s2,
    }

    # 3) Clustered
    t3 = clustered_process(cfg.T, cfg.cluster_rate, cfg.mean_cluster_size, cfg.cluster_jitter, rng)
    r3 = estimate_g2(t3, tau_max=cfg.tau_max, nbins=cfg.nbins)
    # near window tied to cluster jitter scale
    s3 = summarize_g2("clustered", r3.tau_centers, r3.g2, near_tau_max=3.0 * cfg.cluster_jitter)
    outputs["clustered"] = {
        "N": int(len(t3)),
        "cluster_rate_hz": float(cfg.cluster_rate),
        "mean_cluster_size": float(cfg.mean_cluster_size),
        "cluster_jitter_s": float(cfg.cluster_jitter),
        "summary": s3,
    }

    print("=== g2 sanity checks ===")
    for k in ["poisson", "refractory", "clustered"]:
        s = outputs[k]["summary"]
        print(
            f"{k:10s}  near0_mean={s['g2_near0_mean']:.3f}  "
            f"mid_mean={s['g2_mid_mean']:.3f}  near_min={s['g2_near0_min']:.3f}  "
            f"min={s['g2_min']:.3f}  max={s['g2_max']:.3f}"
        )

    # Sanity assertions (not over-tight):
    # Poisson: mid_mean ~ 1 within ~10%
    if not (0.9 <= outputs["poisson"]["summary"]["g2_mid_mean"] <= 1.1):
        raise SystemExit("Poisson g2 mid-range sanity check failed (expected ~1).")

    # Refractory: near0_mean should be clearly below mid_mean in the dead-time-scaled window
    if not (outputs["refractory"]["summary"]["g2_near0_mean"] < 0.85 * outputs["refractory"]["summary"]["g2_mid_mean"]):
        raise SystemExit("Refractory g2 near-zero dip sanity check failed.")

    # Clustered: near0_mean should be above mid_mean in the jitter-scaled window
    if not (outputs["clustered"]["summary"]["g2_near0_mean"] > 1.2 * outputs["clustered"]["summary"]["g2_mid_mean"]):
        raise SystemExit("Clustered g2 near-zero bump sanity check failed.")

    out_path = "results/g2_sanity_checks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"config": cfg.__dict__, "outputs": outputs}, f, indent=2)
    print(f"\nWrote: {out_path}")
    print("PASS: g2 estimator sanity checks")

    raise SystemExit(0)


if __name__ == "__main__":
    main()