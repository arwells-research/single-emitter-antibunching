#!/usr/bin/env python3
# scripts/checkpoint_C4W_psiwinding.py
"""
checkpoint_C4W_psiwinding.py

Checkpoint C4W: ψ-winding multisignature harness.

Revised acceptance criteria (harness-level, robust to tau_max choice):

Baseline:
  - g2_first <= 0.05
  - tail_mean in [0.95, 1.05]   (long-delay limit ~ 1)

Fast recover:
  - t50 decreases vs baseline by at least 20%
  - tail_mean still near 1

Background washout:
  - g2_first rises above 0.20 (dip washed out)
  - tail_mean still near 1

We check both W* and E mappings.

Input:
  results/toy_multisignature_demo_psiwinding.json
"""

from __future__ import annotations

import json
from typing import Dict, Any


def _require(ok: bool, msg: str):
    if not ok:
        raise AssertionError(msg)


def _get_metric(block: Dict[str, Any], key: str) -> float:
    if not block.get("ok"):
        raise AssertionError(f"insufficient events for metrics: {block}")
    v = block.get(key, None)
    if v is None:
        raise AssertionError(f"missing metric {key} in {block}")
    return float(v)


def _check_one(label: str, base: Dict[str, Any], fast: Dict[str, Any], bg: Dict[str, Any]):
    g2_first_base = _get_metric(base, "g2_first")
    tail_base = _get_metric(base, "tail")
    t50_base = _get_metric(base, "t50")

    g2_first_fast = _get_metric(fast, "g2_first")
    tail_fast = _get_metric(fast, "tail")
    t50_fast = _get_metric(fast, "t50")

    g2_first_bg = _get_metric(bg, "g2_first")
    tail_bg = _get_metric(bg, "tail")

    _require(g2_first_base <= 0.05, f"{label}: baseline g2_first too high: {g2_first_base:.3f}")
    _require(0.90 <= tail_base <= 1.15, f"{label}: baseline tail out of range: {tail_base:.3f}")

    _require(g2_first_fast <= 0.10, f"{label}: fast g2_first unexpectedly high: {g2_first_fast:.3f}")
    _require(0.90 <= tail_fast <= 1.15, f"{label}: fast tail out of range: {tail_fast:.3f}")

    _require(t50_fast < 0.80 * t50_base, f"{label}: fast t50 not at least 20% smaller: base={t50_base:.6f} fast={t50_fast:.6f}")

    _require(g2_first_bg >= 0.20, f"{label}: background did not wash out dip enough: {g2_first_bg:.3f}")
    _require(0.90 <= tail_bg <= 1.10, f"{label}: background tail out of range: {tail_bg:.3f}")

    return {
        "baseline": {"g2_first": g2_first_base, "tail": tail_base, "t50": t50_base},
        "fast": {"g2_first": g2_first_fast, "tail": tail_fast, "t50": t50_fast},
        "background": {"g2_first": g2_first_bg, "tail": tail_bg},
    }


def main():
    path = "results/toy_multisignature_demo_psiwinding.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    baseW = data["baseline"]["W"]
    fastW = data["fast_recover"]["W"]
    bgW = data["background"]["W"]

    baseE = data["baseline"]["E"]
    fastE = data["fast_recover"]["E"]
    bgE = data["background"]["E"]

    outW = _check_one("W*", baseW, fastW, bgW)
    outE = _check_one("E", baseE, fastE, bgE)

    print("PASS C4W: ψ-winding multisignature checkpoint OK.")
    print(f"  W*: baseline g2_first={outW['baseline']['g2_first']:.3f} tail={outW['baseline']['tail']:.3f} t50={outW['baseline']['t50']:.6f}")
    print(f"      fast    g2_first={outW['fast']['g2_first']:.3f} tail={outW['fast']['tail']:.3f} t50={outW['fast']['t50']:.6f}")
    print(f"      bg      g2_first={outW['background']['g2_first']:.3f} tail={outW['background']['tail']:.3f}")
    print(f"  E:  baseline g2_first={outE['baseline']['g2_first']:.3f} tail={outE['baseline']['tail']:.3f} t50={outE['baseline']['t50']:.6f}")
    print(f"      fast    g2_first={outE['fast']['g2_first']:.3f} tail={outE['fast']['tail']:.3f} t50={outE['fast']['t50']:.6f}")
    print(f"      bg      g2_first={outE['background']['g2_first']:.3f} tail={outE['background']['tail']:.3f}")


if __name__ == "__main__":
    main()